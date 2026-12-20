"""
run_paper_benchmarks.py - Chạy & tổng hợp so sánh 4 mô hình bài báo Bảng 2.1 cùng GCN/GAT của nhóm.

Hỗ trợ cả CIFAR-10 (32x32, patch 4x4) và Animals-10 (64x64, patch 8x8):
    python run_paper_benchmarks.py --dataset cifar10 --epochs 50
    python run_paper_benchmarks.py --dataset animals10 --epochs 50
Hoặc chạy từng mô hình:
    python run_paper_benchmarks.py --dataset animals10 --epochs 50 --only vig_k8_l3
In bảng đối sánh tổng hợp toàn bộ log đã có:
    python run_paper_benchmarks.py --summary
"""
import argparse
import glob
import json
import os
from typing import List, Tuple

from src.dataset import RESULTS_DIR
from src.train import run_training

# (exp_name, gnn_type, k, num_layers, num_hyperedges)
PAPER_EXPERIMENTS: List[Tuple[str, str, int, int, int]] = [
    ("vig_k8_l3", "vig", 8, 3, 16),          # Han et al. (NeurIPS 2022) [3]
    ("vihgnn_e16_l3", "vihgnn", 8, 3, 16),   # Han et al. (ICCV 2023) [14]
    ("greedyvig_l3", "greedyvig", 8, 3, 16), # Munir et al. (CVPR 2024) [11]
    ("sagvit_l3", "sagvit", 8, 3, 16),       # Venkatraman et al. (2025) [4]
]


def print_comparison_summary() -> None:
    """Đọc toàn bộ history_*.json trong results/logs/ và in bảng đối sánh chuẩn."""
    log_dir = os.path.join(RESULTS_DIR, "logs")
    files = sorted(glob.glob(os.path.join(log_dir, "history_*.json")))
    if not files:
        print(f"Chưa có file log nào trong {log_dir}")
        return

    rows = []
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        c = d["config"]
        h = d["history"]
        best_ep = d["best_epoch"]
        avg_t = sum(h["epoch_time"]) / len(h["epoch_time"])
        ds_name = c.get("dataset", "cifar10").upper()
        best_f1 = d.get("best_macro_f1", None)
        f1_str = f"{best_f1:.2f}%" if best_f1 is not None else "-"
        rows.append((
            ds_name,
            -d["best_val_acc"],
            d["best_val_acc"],
            f1_str,
            c["exp_name"],
            c["gnn_type"].upper(),
            c["k"],
            c["num_layers"],
            d["params"],
            best_ep,
            h["val_loss"][best_ep - 1],
            h["train_acc"][-1],
            avg_t,
        ))

    rows.sort(key=lambda r: (r[0], r[1]))
    print("=" * 116)
    print(f" {'Dataset':<10} {'Thí nghiệm':<24} {'Mô hình':<10} {'k':>3} {'L':>3} {'Tham số':>10} "
          f"{'Best Val':>10} {'MacroF1':>9} {'ValLoss':>9} {'TrainAcc':>9} {'Ep':>4} {'s/Ep':>7}")
    print("-" * 116)
    for ds, _, best_acc, f1_str, name, mtype, k, L, params, ep, vloss, tr_acc, avg_t in rows:
        print(f" {ds:<10} {name:<24} {mtype:<10} {k:>3} {L:>3} {params:>10,} "
              f"{best_acc:>9.2f}% {f1_str:>9} {vloss:>9.4f} {tr_acc:>8.2f}% {ep:>4} {avg_t:>6.2f}s")
    print("=" * 116)


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark 4 mô hình bài báo Bảng 2.1 trên CIFAR-10 / Animals-10")
    p.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "animals10"])
    p.add_argument("--img_size", type=int, default=None)
    p.add_argument("--patch_size", type=int, default=None)
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_batches", type=int, default=None)
    p.add_argument("--only", type=str, default=None, help="Chỉ chạy 1 exp_name (có hoặc không có tiền tố a10_)")
    p.add_argument("--summary", action="store_true", help="Chỉ in bảng so sánh các log đã lưu")
    cli = p.parse_args()

    if cli.summary:
        print_comparison_summary()
        return

    prefix = "a10_" if cli.dataset == "animals10" else ""
    for base_name, gnn_type, k, num_layers, num_hyperedges in PAPER_EXPERIMENTS:
        exp_name = f"{prefix}{base_name}"
        if cli.only and cli.only not in (base_name, exp_name):
            continue
        args = argparse.Namespace(
            dataset=cli.dataset,
            img_size=cli.img_size,
            patch_size=cli.patch_size,
            data_dir=cli.data_dir,
            gnn_type=gnn_type,
            k=k,
            num_layers=num_layers,
            num_hyperedges=num_hyperedges,
            embed_dim=128,
            epochs=cli.epochs,
            batch_size=cli.batch_size,
            lr=1e-3,
            weight_decay=1e-4,
            dropout=0.1,
            grad_clip=1.0,
            seed=42,
            num_workers=cli.num_workers,
            max_batches=cli.max_batches,
            exp_name=exp_name,
        )
        run_training(args)


if __name__ == "__main__":
    main()
