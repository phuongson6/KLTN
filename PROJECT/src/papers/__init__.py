"""
src/papers - Package gồm 4 mô hình đối sánh tách riêng theo Bảng 2.1 (Chương 2):
  1. vig.py       : Vision GNN (ViG) - Han et al., NeurIPS 2022 [3]
  2. vihgnn.py    : Vision HGNN (ViHGNN) - Han et al., ICCV 2023 [14]
  3. greedyvig.py : GreedyViG - Munir et al., CVPR 2024 [11]
  4. sagvit.py    : SAG-ViT - Venkatraman et al., 2025 [4]
"""
import torch.nn as nn

from src.papers.greedyvig import GreedyViGModel
from src.papers.sagvit import SAGViTModel
from src.papers.vig import ViGModel
from src.papers.vihgnn import ViHGNNModel

PAPER_MODEL_NAMES = ("vig", "vihgnn", "greedyvig", "sagvit")

__all__ = [
    "ViGModel",
    "ViHGNNModel",
    "GreedyViGModel",
    "SAGViTModel",
    "PAPER_MODEL_NAMES",
    "build_paper_model",
]


def build_paper_model(
    model_name: str,
    img_size: int = 32,
    patch_size: int = 4,
    in_channels: int = 3,
    embed_dim: int = 128,
    num_layers: int = 3,
    k: int = 8,
    num_hyperedges: int = 16,
    num_classes: int = 10,
    num_heads: int = 4,
    mlp_ratio: float = 2.0,
    dropout: float = 0.1,
) -> nn.Module:
    """Factory khởi tạo thống nhất cho 4 bài báo Bảng 2.1."""
    name = model_name.lower()
    if name == "vig":
        return ViGModel(
            img_size=img_size, patch_size=patch_size, in_channels=in_channels,
            embed_dim=embed_dim, num_layers=num_layers, k=k,
            num_classes=num_classes, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout,
        )
    if name == "vihgnn":
        return ViHGNNModel(
            img_size=img_size, patch_size=patch_size, in_channels=in_channels,
            embed_dim=embed_dim, num_layers=num_layers, num_hyperedges=num_hyperedges,
            num_classes=num_classes, mlp_ratio=mlp_ratio, dropout=dropout,
        )
    if name == "greedyvig":
        return GreedyViGModel(
            in_channels=in_channels, embed_dim=embed_dim, num_layers=num_layers,
            num_classes=num_classes, num_heads=num_heads, mlp_ratio=mlp_ratio,
            dropout=dropout, patch_size=patch_size,
        )
    if name == "sagvit":
        return SAGViTModel(
            in_channels=in_channels, embed_dim=embed_dim, num_layers=num_layers,
            num_classes=num_classes, num_heads=num_heads, mlp_ratio=mlp_ratio,
            dropout=dropout, grid_size=img_size // patch_size, patch_size=patch_size,
        )
    raise ValueError(f"model_name không hợp lệ: '{model_name}'. Chọn một trong {PAPER_MODEL_NAMES}.")
