"""
vig.py - Bài báo 1 (Bảng 2.1, Chương 2): Vision GNN (ViG).

Tham chiếu:
    K. Han et al., "Vision GNN: An Image is Worth Graph of Nodes", NeurIPS 2022 [3].
    Chuyển đổi chuẩn hóa cho CIFAR-10 (32x32 -> lưới 8x8 = 64 nút, D=128).
    Công thức tương ứng trong báo cáo: (2.1) Max-Relative GraphConv, (2.2) Grapher, (2.3) FFN.

Chạy kiểm thử độc lập (từ thư mục PROJECT/):
    python src/papers/vig.py
"""
if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.nn as nn

from src.graph_builder import PatchEmbedding, knn_graph_construction
from src.model import MLPHead, ReadoutLayer, count_parameters
from src.papers.common import gather_knn_features, make_ffn


class MaxRelativeGraphConv(nn.Module):
    """
    Phép tích chập Max-Relative GraphConv đa đầu (Công thức 2.1 trong báo cáo):
        x''_i = [ x_i || max_{j in N(i)} (x_j - x_i) ] * W_update (theo từng head)
    """

    def __init__(self, embed_dim: int = 128, num_heads: int = 4) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim phải chia hết cho num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.nn = nn.Conv1d(embed_dim * 2, embed_dim, kernel_size=1, groups=num_heads, bias=True)

    def forward(self, x: torch.Tensor, knn_idx: torch.Tensor) -> torch.Tensor:
        """Input: x (B, N, D), knn_idx (B, N, k) -> Output: (B, N, D)"""
        B, N, D = x.shape
        H, d_h = self.num_heads, self.head_dim

        neighbors = gather_knn_features(x, knn_idx)             # (B, N, k, D)
        max_diff = (neighbors - x.unsqueeze(2)).amax(dim=2)     # (B, N, D)

        # Xen kẽ [x_head, max_diff_head] theo từng đầu để Conv1d(groups=H) xử lý độc lập
        x_h = x.transpose(1, 2).view(B, H, d_h, N)
        diff_h = max_diff.transpose(1, 2).view(B, H, d_h, N)
        paired = torch.cat([x_h, diff_h], dim=2).reshape(B, 2 * D, N)

        out = self.nn(paired).transpose(1, 2)                   # (B, N, D)
        assert out.shape == (B, N, D)
        return out


class ViGBlock(nn.Module):
    """Khối ViG: Pre-LayerNorm + Grapher (FC1 -> MRConv -> GELU -> FC2) + Residual + FFN."""

    def __init__(
        self,
        embed_dim: int = 128,
        k: int = 8,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.k = k
        self.norm1 = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, embed_dim)
        self.mr_conv = MaxRelativeGraphConv(embed_dim=embed_dim, num_heads=num_heads)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(embed_dim, embed_dim)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = make_ffn(embed_dim, mlp_ratio, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm1(x)
        knn_idx = knn_graph_construction(x_norm, k=self.k)
        h = self.mr_conv(self.fc1(x_norm), knn_idx)
        h = self.fc2(self.act(h))
        y = x + self.drop(h)
        return y + self.ffn(self.norm2(y))


class ViGModel(nn.Module):
    """Mô hình Vision GNN (ViG) thuần đồ thị điều chỉnh cho CIFAR-10 (32x32, 64 nút)."""

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 128,
        num_layers: int = 3,
        k: int = 8,
        num_classes: int = 10,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim, use_pos_embed=True)
        self.blocks = nn.ModuleList(
            [ViGBlock(embed_dim, k=k, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
             for _ in range(num_layers)]
        )
        self.readout = ReadoutLayer()
        self.head = MLPHead(embed_dim=embed_dim, num_classes=num_classes, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nodes = self.patch_embed(x)
        for blk in self.blocks:
            nodes = blk(nodes)
        return self.head(self.readout(nodes))


if __name__ == "__main__":
    model = ViGModel(embed_dim=128, num_layers=3, k=8, num_heads=4, dropout=0.1)
    dummy = torch.randn(4, 3, 32, 32)
    out = model(dummy)
    assert out.shape == (4, 10)
    print(f"[ViG - Han et al., NeurIPS 2022] Input: {tuple(dummy.shape)} -> Output: {tuple(out.shape)} | Params: {count_parameters(model):,}")
