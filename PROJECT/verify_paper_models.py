"""
verify_paper_models.py - Kiểm định 4 mô hình đối sánh từ 4 bài báo Chương 2.

Chạy từ thư mục PROJECT/:
    python verify_paper_models.py

Kiểm tra:
  1. Forward shape (4, 3, 32, 32) -> (4, 10), gradient flow tới toàn bộ tham số, bảng tham số
     đối chiếu cùng GCN và GAT của nhóm.
  2. Overfit 1 Batch (64 ảnh CIFAR-10 thật, 50 bước, lr=1e-3): yêu cầu Acc > 90%, Loss < 0.4.
"""
import os
import sys
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset import DATA_DIR, get_transforms, set_seed  # noqa: E402
from src.model import VisionGNN, count_parameters  # noqa: E402
from src.papers import PAPER_MODEL_NAMES, build_paper_model  # noqa: E402


def check_shapes_and_gradients() -> None:
    print("=" * 72)
    print(" [CHECK P1] CHIỀU TENSOR, GRADIENT & BẢNG THAM SỐ (6 MÔ HÌNH)")
    print("=" * 72)

    x = torch.randn(4, 3, 32, 32)
    rows = []

    for name, m in [
        ("GCN (Nhóm)", VisionGNN(gnn_type="gcn", k=8, num_layers=3, dropout=0.1)),
        ("GAT (Nhóm)", VisionGNN(gnn_type="gat", k=4, num_layers=3, dropout=0.1)),
    ]:
        out = m(x)
        assert out.shape == (4, 10)
        rows.append((name, count_parameters(m), tuple(out.shape)))

    for name in PAPER_MODEL_NAMES:
        m = build_paper_model(name, embed_dim=128, num_layers=3, k=8, num_hyperedges=16, dropout=0.1)
        m.train()
        out = m(x)
        assert out.shape == (4, 10), f"{name}: sai shape {out.shape}"
        assert torch.isfinite(out).all(), f"{name}: đầu ra chứa NaN/Inf!"

        loss = out.sum()
        m.zero_grad()
        loss.backward()
        for p_name, param in m.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"{name}: {p_name} không có gradient!"
                assert torch.isfinite(param.grad).all(), f"{name}: {p_name} có gradient NaN/Inf!"
        rows.append((f"{name.upper()} [bài báo]", count_parameters(m), tuple(out.shape)))

    print(f" {'Mô hình':<24} {'Tham số':>12} {'Shape out':>14}")
    print("-" * 54)
    for label, n_params, shape in rows:
        print(f" {label:<24} {n_params:>12,} {str(shape):>14}")
    print(" [OK] Tất cả 4 mô hình bài báo vượt qua kiểm tra shape & gradient!\n")


def check_overfit_single_batch(steps: int = 50, lr: float = 1e-3) -> Dict[str, List[float]]:
    print("=" * 72)
    print(f" [CHECK P2] OVERFIT 1 BATCH (64 ẢNH CIFAR-10, {steps} BƯỚC, lr={lr})")
    print("=" * 72)

    dataset = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=get_transforms(train=False))
    images, labels = next(iter(DataLoader(dataset, batch_size=64, shuffle=False)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, labels = images.to(device), labels.to(device)
    criterion = nn.CrossEntropyLoss()

    summary: Dict[str, List[float]] = {}
    for name in PAPER_MODEL_NAMES:
        set_seed(42)
        model = build_paper_model(
            name, embed_dim=128, num_layers=3, k=8, num_hyperedges=16, dropout=0.0
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

        model.train()
        final_loss, final_acc = 0.0, 0.0
        for step in range(1, steps + 1):
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            final_loss = float(loss.item())
            final_acc = float((logits.argmax(dim=-1) == labels).float().mean().item() * 100.0)
            if step in (1, 25, steps):
                print(f"   [{name.upper():<9}] Step {step:>2}/{steps} | Loss: {final_loss:.4f} | Acc: {final_acc:6.2f}%")

        assert final_acc > 90.0, f"{name} chỉ đạt {final_acc:.2f}% (yêu cầu > 90%)!"
        assert final_loss < 0.4, f"{name} có Loss={final_loss:.4f} (yêu cầu < 0.4)!"
        print(f" [OK] {name.upper()} ĐẠT: Loss={final_loss:.4f}, Acc={final_acc:.2f}%\n")
        summary[name] = [final_loss, final_acc]

    return summary


if __name__ == "__main__":
    set_seed(42)
    check_shapes_and_gradients()
    check_overfit_single_batch()
    print(">>> TOÀN BỘ 4 MÔ HÌNH BÀI BÁO SẴN SÀNG HUẤN LUYỆN SO SÁNH!")
