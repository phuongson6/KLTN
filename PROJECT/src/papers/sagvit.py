"""
sagvit.py - Bài báo 4 (Bảng 2.1, Chương 2): SAG-ViT.

Tham chiếu:
    S. Venkatraman, J. S. Walia, and P. R. J. Dhanith, "SAG-ViT: a scale-aware, high-fidelity
    patching approach with graph attention for vision transformers",
    Complex & Intelligent Systems, 2025 [4].
    Chuyển đổi chuẩn hóa cho CIFAR-10 (32x32 -> CNN feature map 8x8 = 64 tokens, D=128).
    Công thức tương ứng trong báo cáo: (2.11) trọng số Gauss, (2.12)-(2.13) GAT, (2.14) Self-Attention.

Chạy kiểm thử độc lập (từ thư mục PROJECT/):
    python src/papers/sagvit.py
"""
if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model import MLPHead, ReadoutLayer, count_parameters
from src.papers.common import build_conv_stem


def _build_grid_3x3_mask(grid_size: int) -> torch.Tensor:
    """Tạo mặt nạ lân cận không gian 3x3 (có self-loop) cho lưới grid_size x grid_size."""
    N = grid_size * grid_size
    coords = torch.stack(
        torch.meshgrid(torch.arange(grid_size), torch.arange(grid_size), indexing="ij"),
        dim=-1,
    ).reshape(N, 2)
    diff = (coords.unsqueeze(1) - coords.unsqueeze(0)).abs()
    return (diff[..., 0] <= 1) & (diff[..., 1] <= 1)            # (N, N)


class GaussianGATLayer(nn.Module):
    """
    Tầng GAT trên đồ thị lân cận không gian 3x3 có trọng số cạnh Gauss (CT 2.11–2.13):
        A_{ij} = exp(-||x_i - x_j||_2^2 / (2 * sigma^2))
    """

    def __init__(
        self,
        embed_dim: int = 128,
        grid_size: int = 8,
        num_heads: int = 4,
        dropout: float = 0.1,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.register_buffer("spatial_mask", _build_grid_3x3_mask(grid_size))  # (N, N)
        self.sigma_raw = nn.Parameter(torch.tensor(0.5))

        self.proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.attn_src = nn.Parameter(torch.empty(1, num_heads, 1, self.head_dim))
        self.attn_dst = nn.Parameter(torch.empty(1, num_heads, 1, self.head_dim))
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)

        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)
        self.attn_drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        H, d_h = self.num_heads, self.head_dim

        # Trọng số Gauss log A_{ij} trên khoảng cách đặc trưng đôi một
        sigma = F.softplus(self.sigma_raw) + 1e-3
        dist_sq = torch.cdist(x, x, p=2).pow(2)                 # (B, N, N)
        log_gauss = -dist_sq / (2.0 * sigma * sigma)            # (B, N, N)

        h = self.proj(x).view(B, N, H, d_h).transpose(1, 2)     # (B, H, N, d_h)
        e_src = (h * self.attn_src).sum(dim=-1, keepdim=True)
        e_dst = (h * self.attn_dst).sum(dim=-1, keepdim=True).transpose(-1, -2)
        scores = self.leaky_relu(e_src + e_dst) + log_gauss.unsqueeze(1)
        scores = scores.masked_fill(~self.spatial_mask.view(1, 1, N, N), float("-inf"))

        alpha = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(alpha, h).transpose(1, 2).contiguous().view(B, N, D)
        return self.out_proj(out)


class SAGViTModel(nn.Module):
    """
    Kiến trúc lai CNN + Gaussian-GAT + Transformer Encoder (SAG-ViT [4])
    phiên bản huấn luyện từ đầu trên CIFAR-10 (32x32 -> 8x8 tokens).
    """

    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 128,
        num_layers: int = 3,
        num_classes: int = 10,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        grid_size: int = 8,
        patch_size: int = 4,
    ) -> None:
        super().__init__()
        self.cnn_backbone = build_conv_stem(in_channels=in_channels, embed_dim=embed_dim, downsample_factor=patch_size)
        num_tokens = grid_size * grid_size
        self.pos_embed = nn.Parameter(torch.randn(1, num_tokens, embed_dim) * 0.02)

        self.norm_gat = nn.LayerNorm(embed_dim)
        self.gat = GaussianGATLayer(
            embed_dim=embed_dim, grid_size=grid_size, num_heads=num_heads, dropout=dropout
        )
        self.gat_drop = nn.Dropout(dropout)

        n_tf_layers = max(1, num_layers - 1)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_tf_layers, enable_nested_tensor=False)
        self.readout = ReadoutLayer()
        self.head = MLPHead(embed_dim=embed_dim, num_classes=num_classes, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cnn_backbone(x)                             # (B, D, 8, 8)
        tokens = feat.flatten(2).transpose(1, 2) + self.pos_embed  # (B, 64, D)
        tokens = tokens + self.gat_drop(F.gelu(self.gat(self.norm_gat(tokens))))
        tokens = self.transformer(tokens)
        return self.head(self.readout(tokens))


if __name__ == "__main__":
    model = SAGViTModel(embed_dim=128, num_layers=3, num_heads=4, dropout=0.1, grid_size=8)
    dummy = torch.randn(4, 3, 32, 32)
    out = model(dummy)
    assert out.shape == (4, 10)
    print(f"[SAG-ViT - Venkatraman et al., 2025] Input: {tuple(dummy.shape)} -> Output: {tuple(out.shape)} | Params: {count_parameters(model):,}")
