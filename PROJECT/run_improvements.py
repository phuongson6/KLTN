"""
run_improvements.py - Nhánh thực nghiệm cải tiến đối chứng (Before vs After)
cho bài toán phân loại ảnh động vật trên Animals-10 (tùy chọn thêm CIFAR-10).

Chạy trên Kaggle GPU (sau khi đã chuẩn bị cache Animals-10):
    python run_improvements.py --epochs 50
    python run_improvements.py --only a10_gcn_improved --epochs 50
    python run_improvements.py --include_cifar --epochs 50

Xem bảng so sánh Before vs After từ các file history_*.json:
    python run_improvements.py --compare
"""
import argparse
import json
import os
from typing import Dict, List, Optional

from src.dataset import RESULTS_DIR
from src.train import run_training

LOG_DIR = os.path.join(RESULTS_DIR, "logs")

# Cấu hình cải tiến mặc định (trọng tâm Animals-10)
IMPROVED_EXPERIMENTS: List[Dict] = [
    {
        "exp_name": "a10_gcn_improved",
        "baseline_name": "a10_gcn_k8_l3",
        "dataset": "animals10",
        "gnn_type": "gcn",
        "k": 8,
        "num_layers": 3,
        "use_conv_stem": True,
        "readout_type": "gap_gmp",
        "class_weighted": True,
        "label_smoothing": 0.1,
        "weight_decay": 3e-4,
        "dropout": 0.1,
        "note": "ConvStem + GAP+GMP + ClassW + LS=0.1 + WD=3e-4",
    },
    {
        "exp_name": "a10_sagvit_improved",
        "baseline_name": "a10_sagvit_l3",
        "dataset": "animals10",
        "gnn_type": "sagvit",
        "k": 8,
        "num_layers": 3,
        "use_conv_stem": False,
        "readout_type": "gap",
        "class_weighted": True,
        "label_smoothing": 0.1,
        "weight_decay": 5e-4,
        "dropout": 0.2,
        "note": "ClassW + LS=0.1 + WD=5e-4 + Drop=0.2",
    },
]

OPTIONAL_CIFAR_EXPERIMENTS: List[Dict] = [
    {
        "exp_name": "gcn_k8_l3_improved",
        "baseline_name": "gcn_k8_l3",
        "dataset": "cifar10",
        "gnn_type": "gcn",
        "k": 8,
        "num_layers": 3,
        "use_conv_stem": True,
        "readout_type": "gap_gmp",
        "class_weighted": False,
        "label_smoothing": 0.1,
        "weight_decay": 3e-4,
        "dropout": 0.1,
        "note": "ConvStem + GAP+GMP + LS=0.1 + WD=3e-4",
    },
]


def _load_log(exp_name: str) -> Optional[Dict]:
    path = os.path.join(LOG_DIR, f"history_{exp_name}.json")
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_metrics(data: Optional[Dict]) -> Optional[Dict[str, float]]:
    if data is None:
        return None
    hist = data.get("history", {})
    tr_accs = hist.get("train_acc", [])
    va_accs = hist.get("val_acc", [])
    gap = (tr_accs[-1] - va_accs[-1]) if (tr_accs and va_accs) else float("nan")
    return {
        "best_acc": float(data.get("best_val_acc", float("nan"))),
        "best_f1": float(data["best_macro_f1"]) if data.get("best_macro_f1") is not None else float("nan"),
        "gap": float(gap),
        "params": int(data.get("params", 0)),
    }


def _fmt_delta(after: float, before: float) -> str:
    if after != after or before != before:  # NaN check
        return "   n/a"
    return f"{after - before:+6.2f}"


def print_comparison_table(specs: List[Dict]) -> None:
    print("=" * 108)
    print(" SO SÁNH ĐỐI CHỨNG TRƯỚC / SAU CẢI TIẾN (BEFORE vs AFTER)")
    print("=" * 108)
    header = (
        f"{'Pair (Before -> After)':<40} | {'Acc B->A (Δ)':<20} | "
        f"{'F1 B->A (Δ)':<20} | {'Gap B->A (Δ)':<19}"
    )
    print(header)
    print("-" * 108)

    for cfg in specs:
        base_m = _extract_metrics(_load_log(cfg["baseline_name"]))
        imp_m = _extract_metrics(_load_log(cfg["exp_name"]))
        pair = f"{cfg['baseline_name']} -> {cfg['exp_name']}"

        if base_m is None:
            print(f"{pair:<40} | (thiếu baseline {cfg['baseline_name']})")
            continue
        if imp_m is None:
            print(f"{pair:<40} | (chưa chạy {cfg['exp_name']})")
            continue

        acc_str = f"{base_m['best_acc']:.2f}->{imp_m['best_acc']:.2f} ({_fmt_delta(imp_m['best_acc'], base_m['best_acc']).strip()})"
        f1_b = f"{base_m['best_f1']:.2f}" if base_m["best_f1"] == base_m["best_f1"] else "n/a"
        f1_a = f"{imp_m['best_f1']:.2f}" if imp_m["best_f1"] == imp_m["best_f1"] else "n/a"
        f1_str = f"{f1_b}->{f1_a} ({_fmt_delta(imp_m['best_f1'], base_m['best_f1']).strip()})"
        gap_str = f"{base_m['gap']:+.2f}->{imp_m['gap']:+.2f} ({_fmt_delta(imp_m['gap'], base_m['gap']).strip()})"

        print(f"{pair:<40} | {acc_str:<20} | {f1_str:<20} | {gap_str:<19}")
        print(f"   └─ {cfg['note']} (params: {base_m['params']:,} -> {imp_m['params']:,})")

    print("=" * 108)


def main() -> None:
    p = argparse.ArgumentParser(description="Chạy nhánh cải tiến đối chứng Before vs After")
    p.add_argument("--only", type=str, default=None, help="Chỉ chạy 1 exp_name cụ thể")
    p.add_argument("--include_cifar", action="store_true", help="Thêm gcn_k8_l3_improved trên CIFAR-10")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_batches", type=int, default=None)
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--compare", action="store_true", help="Chỉ in bảng so sánh Before vs After từ logs")
    cli = p.parse_args()

    specs = list(IMPROVED_EXPERIMENTS)
    if cli.include_cifar:
        specs.extend(OPTIONAL_CIFAR_EXPERIMENTS)

    if cli.compare:
        print_comparison_table(specs)
        return

    selected = [cfg for cfg in specs if not cli.only or cli.only == cfg["exp_name"]]
    if not selected:
        valid = [cfg["exp_name"] for cfg in specs]
        raise ValueError(f"Không tìm thấy exp_name='{cli.only}'. Các lựa chọn hợp lệ: {valid}")

    for cfg in selected:
        args = argparse.Namespace(
            dataset=cfg["dataset"],
            img_size=None,
            patch_size=None,
            data_dir=cli.data_dir,
            gnn_type=cfg["gnn_type"],
            k=cfg["k"],
            num_layers=cfg["num_layers"],
            num_hyperedges=16,
            embed_dim=128,
            epochs=cli.epochs,
            batch_size=cli.batch_size,
            lr=1e-3,
            weight_decay=cfg["weight_decay"],
            dropout=cfg["dropout"],
            grad_clip=1.0,
            seed=42,
            num_workers=cli.num_workers,
            max_batches=cli.max_batches,
            exp_name=cfg["exp_name"],
            use_conv_stem=cfg["use_conv_stem"],
            readout_type=cfg["readout_type"],
            label_smoothing=cfg["label_smoothing"],
            class_weighted=cfg["class_weighted"],
        )
        run_training(args)

    print_comparison_table(specs)


if __name__ == "__main__":
    main()
