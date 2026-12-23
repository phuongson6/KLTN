"""
train.py - SPRINT 4 / GATE 3: Vòng lặp huấn luyện & đánh giá Vision GNN / 4 bài báo
trên CIFAR-10 (32x32, patch 4x4) và Animals-10 (64x64, patch 8x8).

Chạy (từ thư mục PROJECT/):
    python src/train.py --dataset cifar10 --gnn_type gcn --k 4 --num_layers 3 --epochs 50 --exp_name gcn_k4_l3_baseline
    python src/train.py --dataset animals10 --gnn_type gcn --k 8 --num_layers 3 --epochs 50 --exp_name a10_gcn_k8_l3

Đầu ra:
    results/checkpoints/best_<exp_name>.pth  (trọng số tốt nhất theo Val Acc + config)
    results/logs/history_<exp_name>.json     (Loss/Acc/Macro-F1/LR/thời gian từng epoch)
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

from src.dataset import CKPT_DIR, DATASET_DEFAULTS, RESULTS_DIR, get_dataloaders, set_seed  # noqa: E402
from src.model import VisionGNN, count_parameters  # noqa: E402
from src.papers import PAPER_MODEL_NAMES, build_paper_model  # noqa: E402

LOG_DIR = os.path.join(RESULTS_DIR, "logs")


def resolve_dataset_dims(args: argparse.Namespace) -> Tuple[str, int, int]:
    """Lấy (dataset, img_size, patch_size), tự suy diễn mặc định nếu không truyền rõ."""
    dataset = getattr(args, "dataset", "cifar10").lower()
    default_img, default_patch = DATASET_DEFAULTS[dataset]
    img_size = getattr(args, "img_size", None)
    patch_size = getattr(args, "patch_size", None)
    return (
        dataset,
        img_size if img_size is not None else default_img,
        patch_size if patch_size is not None else default_patch,
    )


def compute_class_weights(train_dataset, num_classes: int = 10) -> torch.Tensor:
    """
    Tính trọng số nghịch đảo tần suất lớp trên tập train (chuẩn hóa mean = 1.0)
    nhằm cải thiện Macro-F1 trên dữ liệu mất cân bằng như Animals-10.
    """
    if isinstance(train_dataset, torch.utils.data.Subset):
        base_targets = train_dataset.dataset.targets
        indices = train_dataset.indices
        labels = torch.tensor([int(base_targets[i]) for i in indices], dtype=torch.long)
    elif hasattr(train_dataset, "targets"):
        labels = torch.as_tensor(train_dataset.targets, dtype=torch.long)
    else:
        labels = torch.tensor([int(train_dataset[i][1]) for i in range(len(train_dataset))], dtype=torch.long)

    counts = torch.bincount(labels, minlength=num_classes).float()
    weights = 1.0 / counts.clamp_min(1.0)
    weights = weights / weights.mean()
    return weights


def compute_macro_f1(preds: torch.Tensor, targets: torch.Tensor, num_classes: int = 10) -> float:
    """Tính Macro-F1 (%) bằng PyTorch thuần — hữu ích cho dữ liệu lệch lớp như Animals-10."""
    f1_sum = 0.0
    active = 0
    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).sum().item()
        fp = ((preds == c) & (targets != c)).sum().item()
        fn = ((preds != c) & (targets == c)).sum().item()
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1_sum += (2.0 * tp) / denom
            active += 1
    return 100.0 * f1_sum / max(1, active)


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
    num_classes: int = 10,
) -> Tuple[float, float, float]:
    """Đánh giá trên tập Test/Val. Trả về (avg_loss, accuracy %, macro_f1 %)."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []
    for i, (images, labels) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        preds = logits.argmax(dim=-1)
        bs = labels.size(0)
        total_loss += loss.item() * bs
        correct += (preds == labels).sum().item()
        total += bs
        all_preds.append(preds.cpu())
        all_targets.append(labels.cpu())

    macro_f1 = compute_macro_f1(torch.cat(all_preds), torch.cat(all_targets), num_classes=num_classes)
    return total_loss / total, 100.0 * correct / total, macro_f1


def build_model(args: argparse.Namespace) -> nn.Module:
    _, img_size, patch_size = resolve_dataset_dims(args)
    if args.gnn_type in ("gcn", "gat"):
        return VisionGNN(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=3,
            embed_dim=args.embed_dim,
            num_layers=args.num_layers,
            k=args.k,
            num_classes=10,
            gnn_type=args.gnn_type,
            num_heads=4,
            dropout=args.dropout,
            dynamic_graph=True,
            use_conv_stem=getattr(args, "use_conv_stem", False),
            readout_type=getattr(args, "readout_type", "gap"),
        )
    if args.gnn_type in PAPER_MODEL_NAMES:
        return build_paper_model(
            model_name=args.gnn_type,
            img_size=img_size,
            patch_size=patch_size,
            in_channels=3,
            embed_dim=args.embed_dim,
            num_layers=args.num_layers,
            k=args.k,
            num_hyperedges=getattr(args, "num_hyperedges", 16),
            num_classes=10,
            num_heads=4,
            dropout=args.dropout,
        )
    raise ValueError(f"gnn_type không hỗ trợ: {args.gnn_type}")


def run_training(args: argparse.Namespace) -> Dict[str, List[float]]:
    set_seed(args.seed)
    dataset, img_size, patch_size = resolve_dataset_dims(args)
    args.dataset = dataset
    args.img_size = img_size
    args.patch_size = patch_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    train_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        dataset=dataset,
        img_size=img_size,
        data_dir=getattr(args, "data_dir", None),
        seed=args.seed,
    )
    model = build_model(args).to(device)
    n_params = count_parameters(model)

    use_conv_stem = getattr(args, "use_conv_stem", False)
    readout_type = getattr(args, "readout_type", "gap")
    label_smoothing = getattr(args, "label_smoothing", 0.0)
    class_weighted = getattr(args, "class_weighted", False)

    class_weights: Optional[torch.Tensor] = None
    if class_weighted:
        class_weights = compute_class_weights(train_loader.dataset, num_classes=10).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    flags: List[str] = []
    if args.gnn_type in ("gcn", "gat"):
        if use_conv_stem:
            flags.append("conv_stem")
        if readout_type != "gap":
            flags.append(f"readout={readout_type}")
    if class_weighted:
        flags.append("class_weighted")
    if label_smoothing > 0.0:
        flags.append(f"ls={label_smoothing}")
    if args.weight_decay != 1e-4:
        flags.append(f"wd={args.weight_decay:g}")
    if args.dropout != 0.1:
        flags.append(f"drop={args.dropout:g}")
    flags_str = f" | flags=[{', '.join(flags)}]" if flags else ""

    print("=" * 84)
    print(f" THỰC NGHIỆM: {args.exp_name} | {dataset.upper()} ({img_size}x{img_size}, p={patch_size})"
          f" | {args.gnn_type.upper()} | k={args.k} | L={args.num_layers}"
          f" | params={n_params:,} | device={device}{flags_str}")
    print("=" * 84)

    history: Dict[str, List[float]] = {
        "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
        "val_macro_f1": [], "lr": [], "epoch_time": [],
    }
    best_acc, best_f1, best_epoch = 0.0, 0.0, 0
    ckpt_path = os.path.join(CKPT_DIR, f"best_{args.exp_name}.pth")
    hist_path = os.path.join(LOG_DIR, f"history_{args.exp_name}.json")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        lr_now = optimizer.param_groups[0]["lr"]
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, args.grad_clip, args.max_batches
        )
        va_loss, va_acc, va_f1 = evaluate(model, test_loader, criterion, device, args.max_batches)
        scheduler.step()
        dt = time.time() - t0

        for key, val in zip(
            ("train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1", "lr", "epoch_time"),
            (tr_loss, tr_acc, va_loss, va_acc, va_f1, lr_now, dt),
        ):
            history[key].append(float(val))

        flag = ""
        if va_acc > best_acc:
            best_acc, best_f1, best_epoch = va_acc, va_f1, epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": vars(args),
                    "best_val_acc": best_acc,
                    "best_macro_f1": best_f1,
                    "epoch": epoch,
                    "params": n_params,
                },
                ckpt_path,
            )
            flag = "  * best"

        print(
            f"Epoch [{epoch}/{args.epochs}] - Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc:.2f}% | "
            f"Val Loss: {va_loss:.4f} | Val Acc: {va_acc:.2f}% | Val F1: {va_f1:.2f}% | "
            f"LR: {lr_now:.2e} | {dt:.1f}s{flag}"
        )

        # Ghi lịch sử sau mỗi epoch để không mất dữ liệu nếu phiên Kaggle bị ngắt
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(
                {"config": vars(args), "params": n_params, "best_val_acc": best_acc,
                 "best_macro_f1": best_f1, "best_epoch": best_epoch, "history": history},
                f, ensure_ascii=False, indent=2,
            )

    print(f"\n>>> Xong {args.exp_name}: Best Val Acc = {best_acc:.2f}% | Macro-F1 = {best_f1:.2f}% (epoch {best_epoch})")
    print(f"    Checkpoint: {ckpt_path}\n    Lịch sử   : {hist_path}")
    return history


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Huấn luyện Vision GNN & 4 mô hình đối sánh trên CIFAR-10 / Animals-10")
    p.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "animals10"])
    p.add_argument("--img_size", type=int, default=None, help="Mặc định: 32 (cifar10), 64 (animals10)")
    p.add_argument("--patch_size", type=int, default=None, help="Mặc định: 4 (cifar10), 8 (animals10)")
    p.add_argument("--data_dir", type=str, default=None, help="Đường dẫn raw-img tùy chọn cho Animals-10")
    p.add_argument(
        "--gnn_type",
        type=str,
        default="gcn",
        choices=["gcn", "gat", *PAPER_MODEL_NAMES],
    )
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--num_layers", type=int, default=3)
    p.add_argument("--num_hyperedges", type=int, default=16, help="Số siêu cạnh E cho ViHGNN")
    p.add_argument("--embed_dim", type=int, default=128)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--use_conv_stem", action="store_true", help="Dùng ConvPatchStem thay PatchEmbedding tuyến tính (GCN/GAT)")
    p.add_argument("--readout_type", type=str, default="gap", choices=["gap", "gap_gmp"], help="Kiểu gộp nút Readout (GCN/GAT)")
    p.add_argument("--label_smoothing", type=float, default=0.0, help="Hệ số label smoothing cho CrossEntropyLoss")
    p.add_argument("--class_weighted", action="store_true", help="Cân bằng trọng số lớp nghịch đảo tần suất khi train")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_batches", type=int, default=None, help="Giới hạn số batch/epoch (dry-run trên CPU)")
    p.add_argument("--exp_name", type=str, default="gcn_k4_l3_baseline")
    return p.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
