"""
vihgnn.py - Bài báo 2 (Bảng 2.1, Chương 2): Vision HGNN (ViHGNN).

Tham chiếu:
    Y. Han et al., "Vision HGNN: An Image is More than a Graph of Nodes", ICCV 2023 [14].
    Chuyển đổi chuẩn hóa cho CIFAR-10 (32x32 -> lưới 8x8 = 64 nút, D=128, E=16 siêu cạnh).
    Công thức tương ứng trong báo cáo: (2.4) ma trận liên thuộc H, (2.5) tích chập siêu đồ thị, (2.6) FCM.

Chạy kiểm thử độc lập (từ thư mục PROJECT/):
    python src/papers/vihgnn.py
"""
if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.graph_builder import PatchEmbedding
from src.model import MLPHead, ReadoutLayer, count_parameters
from src.papers.common import make_ffn


@torch.no_grad()
def fuzzy_c_means_hypergraph(
    x: torch.Tensor,
    num_hyperedges: int = 16,
    m: float = 2.0,
    n_iters: int = 5,
) -> torch.Tensor:
    """
    Dựng ma trận liên thuộc siêu đồ thị H (B, N, E) bằng phân cụm mờ FCM (CT 2.6).
    Cập nhật không lan truyền gradient theo thiết kế của ViHGNN [14].
    """
    B, N, _ = x.shape
    E = min(num_hyperedges, N)
    x_norm = F.normalize(x, p=2, dim=-1)

    init_idx = torch.linspace(0, N - 1, steps=E, device=x.device).long()
    centers = x_norm[:, init_idx, :].clone()                     # (B, E, D)
    exp_power = -1.0 / (m - 1.0)

    u = torch.full((B, N, E), 1.0 / E, device=x.device, dtype=x.dtype)
    for _ in range(n_iters):
        dist_sq = torch.cdist(x_norm, centers, p=2).pow(2).clamp(min=1e-8)  # (B, N, E)
        inv_dist = dist_sq.pow(exp_power)
        u = inv_dist / inv_dist.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        u_m = u.pow(m)
        denom = u_m.sum(dim=1).unsqueeze(-1).clamp(min=1e-8)
        centers = torch.bmm(u_m.transpose(1, 2), x_norm) / denom

    # Mỗi nút luôn có ít nhất 1 cụm có độ thuộc >= 1/E nên D_v >= 1
    return (u >= (1.0 / E)).to(x.dtype)


class HypergraphConvLayer(nn.Module):
    """
    Tầng tích chập siêu đồ thị 2 giai đoạn nút -> siêu cạnh -> nút (CT 2.5):
        X' = D_v^(-1/2) * H * W * D_e^(-1) * H^T * D_v^(-1/2) * X * Theta
    """

    def __init__(self, embed_dim: int = 128, num_hyperedges: int = 16, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_hyperedges = num_hyperedges
        self.edge_logits = nn.Parameter(torch.zeros(num_hyperedges))
        self.theta = nn.Linear(embed_dim, embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        E = H.size(-1)
        w = F.softplus(self.edge_logits[:E])                    # (E,) trọng số siêu cạnh dương
        d_v = (H * w.view(1, 1, E)).sum(dim=-1).clamp(min=1e-6) # (B, N)
        d_e = H.sum(dim=1).clamp(min=1e-6)                      # (B, E)

        d_v_inv_sqrt = d_v.rsqrt().unsqueeze(-1)                # (B, N, 1)
        x_norm = x * d_v_inv_sqrt

        # Nút -> Siêu cạnh -> Nút
        e_feat = torch.bmm(H.transpose(1, 2), x_norm)           # (B, E, D)
        e_feat = e_feat * (w.view(1, E, 1) / d_e.unsqueeze(-1))
        out = torch.bmm(H, e_feat) * d_v_inv_sqrt               # (B, N, D)
        return self.theta(self.drop(out))


class ViHGNNBlock(nn.Module):
    """Khối ViHGNN: Pre-LayerNorm + FCM Hypergraph + HGNN + GELU + Residual + FFN."""

    def __init__(
        self,
        embed_dim: int = 128,
        num_hyperedges: int = 16,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_hyperedges = num_hyperedges
        self.norm1 = nn.LayerNorm(embed_dim)
        self.hgnn = HypergraphConvLayer(embed_dim=embed_dim, num_hyperedges=num_hyperedges, dropout=dropout)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = make_ffn(embed_dim, mlp_ratio, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm1(x)
        H = fuzzy_c_means_hypergraph(x_norm, num_hyperedges=self.num_hyperedges)
        y = x + self.drop(self.act(self.hgnn(x_norm, H)))
        return y + self.ffn(self.norm2(y))


class ViHGNNModel(nn.Module):
    """Mô hình Vision Hypergraph Neural Network (ViHGNN) cho CIFAR-10 (64 nút)."""

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 128,
        num_layers: int = 3,
        num_hyperedges: int = 16,
        num_classes: int = 10,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim, use_pos_embed=True)
        self.blocks = nn.ModuleList(
            [ViHGNNBlock(embed_dim, num_hyperedges=num_hyperedges, mlp_ratio=mlp_ratio, dropout=dropout)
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
    model = ViHGNNModel(embed_dim=128, num_layers=3, num_hyperedges=16, dropout=0.1)
    dummy = torch.randn(4, 3, 32, 32)
    out = model(dummy)
    assert out.shape == (4, 10)
    print(f"[ViHGNN - Han et al., ICCV 2023] Input: {tuple(dummy.shape)} -> Output: {tuple(out.shape)} | Params: {count_parameters(model):,}")
