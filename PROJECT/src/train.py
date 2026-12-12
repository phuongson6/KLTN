"""
train.py - SPRINT 4 / GATE 3: Vòng lặp huấn luyện & đánh giá Vision GNN trên CIFAR-10.

Chạy (từ thư mục PROJECT/):
    python src/train.py --gnn_type gcn --k 4 --num_layers 3 --epochs 50 --exp_name gcn_k4_l3_baseline

Đầu ra:
    results/checkpoints/best_<exp_name>.pth  (trọng số tốt nhất theo Val Acc + config)
    results/logs/history_<exp_name>.json     (Loss/Acc/LR/thời gian từng epoch)
"""
import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

# Cho phép chạy trực tiếp `python src/train.py` (thêm PROJECT/ vào sys.path)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import CKPT_DIR, RESULTS_DIR, get_dataloaders, set_seed  # noqa: E402
from src.model import VisionGNN, count_parameters  # noqa: E402

LOG_DIR = os.path.join(RESULTS_DIR, "logs")


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
    max_batches: Optional[int] = None,
) -> Tuple[float, float]:
    """Huấn luyện 1 epoch. Trả về (avg_loss, accuracy %)."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for i, (images, labels) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        # Cắt gradient để Dynamic k-NN không bị dao động mạnh
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        total += bs
    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Tuple[float, float]:
    """Đánh giá trên tập Test/Val. Trả về (avg_loss, accuracy %)."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for i, (images, labels) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        bs = labels.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        total += bs
    return total_loss / total, 100.0 * correct / total


def build_model(args: argparse.Namespace) -> VisionGNN:
    return VisionGNN(
        img_size=32,
        patch_size=4,
        in_channels=3,
        embed_dim=args.embed_dim,
        num_layers=args.num_layers,
        k=args.k,
        num_classes=10,
        gnn_type=args.gnn_type,
        num_heads=4,
        dropout=args.dropout,
        dynamic_graph=True,
    )


def run_training(args: argparse.Namespace) -> Dict[str, List[float]]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    train_loader, test_loader = get_dataloaders(batch_size=args.batch_size, num_workers=args.num_workers)
    model = build_model(args).to(device)
    n_params = count_parameters(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    print("=" * 78)
    print(f" THỰC NGHIỆM: {args.exp_name} | {args.gnn_type.upper()} | k={args.k} | L={args.num_layers}"
          f" | params={n_params:,} | device={device}")
    print("=" * 78)

    history: Dict[str, List[float]] = {
        "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": [], "epoch_time": [],
    }
    best_acc, best_epoch = 0.0, 0
    ckpt_path = os.path.join(CKPT_DIR, f"best_{args.exp_name}.pth")
    hist_path = os.path.join(LOG_DIR, f"history_{args.exp_name}.json")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        lr_now = optimizer.param_groups[0]["lr"]
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, args.grad_clip, args.max_batches
        )
        va_loss, va_acc = evaluate(model, test_loader, criterion, device, args.max_batches)
        scheduler.step()
        dt = time.time() - t0

        for key, val in zip(
            ("train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time"),
            (tr_loss, tr_acc, va_loss, va_acc, lr_now, dt),
        ):
            history[key].append(float(val))

        flag = ""
        if va_acc > best_acc:
            best_acc, best_epoch = va_acc, epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": vars(args),
                    "best_val_acc": best_acc,
                    "epoch": epoch,
                    "params": n_params,
                },
                ckpt_path,
            )
            flag = "  * best"

        print(
            f"Epoch [{epoch}/{args.epochs}] - Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc:.2f}% | "
            f"Val Loss: {va_loss:.4f} | Val Acc: {va_acc:.2f}% | LR: {lr_now:.2e} | {dt:.1f}s{flag}"
        )

        # Ghi lịch sử sau mỗi epoch để không mất dữ liệu nếu phiên Kaggle bị ngắt
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(
                {"config": vars(args), "params": n_params, "best_val_acc": best_acc,
                 "best_epoch": best_epoch, "history": history},
                f, ensure_ascii=False, indent=2,
            )

    print(f"\n>>> Xong {args.exp_name}: Best Val Acc = {best_acc:.2f}% (epoch {best_epoch})")
    print(f"    Checkpoint: {ckpt_path}\n    Lịch sử   : {hist_path}")
    return history


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Huấn luyện Vision GNN (GCN/GAT) trên CIFAR-10")
    p.add_argument("--gnn_type", type=str, default="gcn", choices=["gcn", "gat"])
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--num_layers", type=int, default=3)
    p.add_argument("--embed_dim", type=int, default=128)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_batches", type=int, default=None, help="Giới hạn số batch/epoch (dry-run trên CPU)")
    p.add_argument("--exp_name", type=str, default="gcn_k4_l3_baseline")
    return p.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
