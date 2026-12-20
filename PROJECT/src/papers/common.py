"""
common.py - Các hàm tiện ích dùng chung cho 4 mô hình bài báo trong Bảng 2.1 (Chương 2).
"""
import math

import torch
import torch.nn as nn


def make_ffn(embed_dim: int, mlp_ratio: float, dropout: float) -> nn.Sequential:
    """Khối Feed-Forward Network chuẩn cho mỗi nút."""
    hidden_dim = int(embed_dim * mlp_ratio)
    return nn.Sequential(
        nn.Linear(embed_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, embed_dim),
        nn.Dropout(dropout),
    )


def build_conv_stem(in_channels: int = 3, embed_dim: int = 128, downsample_factor: int = 4) -> nn.Sequential:
    """
    Tạo Conv Stem giảm mẫu theo lũy thừa của 2 để giữ bản đồ đặc trưng 8x8 = 64 nút:
      - downsample_factor = 4  (CIFAR-10 32x32  -> 8x8): 3 -> 64 -> 128
      - downsample_factor = 8  (Animals-10 64x64 -> 8x8): 3 -> 32 -> 64 -> 128
      - downsample_factor = 16 (128x128          -> 8x8): 3 -> 16 -> 32 -> 64 -> 128
    """
    assert downsample_factor >= 2 and (downsample_factor & (downsample_factor - 1)) == 0, (
        f"downsample_factor phải là lũy thừa của 2 (>=2), nhận {downsample_factor}"
    )
    num_stages = int(math.log2(downsample_factor))
    layers = []
    in_c = in_channels
    for i in range(num_stages):
        out_c = embed_dim // (2 ** (num_stages - 1 - i))
        layers.extend([
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.GELU(),
        ])
        in_c = out_c
    return nn.Sequential(*layers)


def gather_knn_features(x: torch.Tensor, knn_idx: torch.Tensor) -> torch.Tensor:
    """
    Trích xuất đặc trưng của k láng giềng gần nhất cho từng nút.
    Input : x (B, N, D), knn_idx (B, N, k)
    Output: neighbors (B, N, k, D)
    """
    B, N, D = x.shape
    k = knn_idx.size(-1)
    offsets = torch.arange(B, device=x.device).view(B, 1, 1) * N
    flat_idx = (knn_idx + offsets).reshape(-1)
    return x.reshape(B * N, D)[flat_idx].view(B, N, k, D)
