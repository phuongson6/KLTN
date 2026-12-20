"""
greedyvig.py - Bài báo 3 (Bảng 2.1, Chương 2): GreedyViG.

Tham chiếu:
    M. Munir et al., "GreedyViG: Dynamic Axial Graph Construction for Efficient Vision GNNs",
    CVPR 2024 [11].
    Chuyển đổi chuẩn hóa cho CIFAR-10 (32x32 -> Conv Stem -> bản đồ 8x8 = 64 nút, D=128).
    Công thức tương ứng trong báo cáo: (2.7)-(2.9) DAGC, (2.10) Dynamic Grapher + CPE.

Chạy kiểm thử độc lập (từ thư mục PROJECT/):
    python src/papers/greedyvig.py
"""
if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.nn as nn

from src.model import MLPHead, count_parameters
from src.papers.common import build_conv_stem


class DAGC2d(nn.Module):
    """
    Dynamic Axial Graph Construction (DAGC - Công thức 2.7–2.9):
      1. Ước lượng (mu, sigma) bằng hoán đổi chéo 4 góc phần tư.
      2. Dịch vòng theo trục dọc & ngang, giữ cạnh khi khoảng cách < mu - sigma.
      3. Tổng hợp Max-Relative trên mặt nạ nhị phân.
    """

    def __init__(self, dim: int = 128, num_heads: int = 4) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.nn = nn.Conv2d(dim * 2, dim, kernel_size=1, groups=num_heads, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x_swap = torch.roll(x, shifts=(H // 2, W // 2), dims=(2, 3))
        dist_diag = torch.norm(x - x_swap, p=2, dim=1, keepdim=True)     # (B, 1, H, W)
        mu = dist_diag.mean(dim=(2, 3), keepdim=True)
        sigma = dist_diag.std(dim=(2, 3), keepdim=True, unbiased=False)
        thresh = mu - sigma

        max_rel = torch.zeros_like(x)
        for s in range(1, H):
            x_v = torch.roll(x, shifts=s, dims=2)
            mask_v = (torch.norm(x_v - x, p=2, dim=1, keepdim=True) < thresh).to(x.dtype)
            max_rel = torch.maximum(max_rel, (x_v - x) * mask_v)

        for s in range(1, W):
            x_h = torch.roll(x, shifts=s, dims=3)
            mask_h = (torch.norm(x_h - x, p=2, dim=1, keepdim=True) < thresh).to(x.dtype)
            max_rel = torch.maximum(max_rel, (x_h - x) * mask_h)

        # Ghép theo từng head để phù hợp Conv2d(groups=num_heads)
        hd = self.head_dim
        x_split = x.view(B, self.num_heads, hd, H, W)
        rel_split = max_rel.view(B, self.num_heads, hd, H, W)
        paired = torch.cat([x_split, rel_split], dim=2).reshape(B, 2 * C, H, W)
        return self.nn(paired)


class DAGCBlock(nn.Module):
    """Khối GreedyViG: CPE + Dynamic Grapher (DAGC) + Residual nối tiếp FFN 4D + Residual."""

    def __init__(self, dim: int = 128, num_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.1) -> None:
        super().__init__()
        self.cpe = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=True)
        self.norm1 = nn.BatchNorm2d(dim)
        self.fc1 = nn.Conv2d(dim, dim, kernel_size=1)
        self.dagc = DAGC2d(dim=dim, num_heads=num_heads)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(dim, dim, kernel_size=1)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        hidden_dim = int(dim * mlp_ratio)
        self.norm2 = nn.BatchNorm2d(dim)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(hidden_dim, dim, kernel_size=1),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.norm1(x)
        x_pos = x_in + self.cpe(x_in)
        h = self.fc2(self.act(self.dagc(self.fc1(x_pos))))
        y = x + self.drop(h)
        return y + self.ffn(self.norm2(y))


class GreedyViGModel(nn.Module):
    """Mô hình lai CNN–GNN GreedyViG điều chỉnh cho ảnh CIFAR-10 (32x32 -> bản đồ 8x8)."""

    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 128,
        num_layers: int = 3,
        num_classes: int = 10,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        patch_size: int = 4,
    ) -> None:
        super().__init__()
        self.stem = build_conv_stem(in_channels=in_channels, embed_dim=embed_dim, downsample_factor=patch_size)
        self.blocks = nn.ModuleList(
            [DAGCBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
             for _ in range(num_layers)]
        )
        self.head = MLPHead(embed_dim=embed_dim, num_classes=num_classes, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)                                     # (B, D, 8, 8)
        for blk in self.blocks:
            feat = blk(feat)
        graph_emb = feat.mean(dim=(2, 3))                       # (B, D)
        return self.head(graph_emb)


if __name__ == "__main__":
    model = GreedyViGModel(embed_dim=128, num_layers=3, num_heads=4, dropout=0.1)
    dummy = torch.randn(4, 3, 32, 32)
    out = model(dummy)
    assert out.shape == (4, 10)
    print(f"[GreedyViG - Munir et al., CVPR 2024] Input: {tuple(dummy.shape)} -> Output: {tuple(out.shape)} | Params: {count_parameters(model):,}")
