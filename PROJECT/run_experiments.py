"""
run_experiments.py - SPRINT 4 / GATE 3 (Check 3.3): chạy đúng 4 cấu hình thực nghiệm gọn.

Trên Kaggle (Accelerator: GPU, Internet: On):
    !git clone https://github.com/phuongson6/KLTN.git
    %cd KLTN/PROJECT
    !python run_experiments.py --epochs 50
Kết quả nằm ở /kaggle/working/results/{checkpoints,logs} -> tải Output về PROJECT/results/.
Chạy thử nhanh trên máy: python run_experiments.py --epochs 1 --max_batches 3 --num_workers 0
"""
import argparse

from src.train import run_training

# (exp_name, gnn_type, k, num_layers)
EXPERIMENTS = [
    ("gcn_k4_l3_baseline", "gcn", 4, 3),  # Exp 1: Baseline
    ("gcn_k8_l3", "gcn", 8, 3),           # Exp 2: thay đổi k
    ("gcn_k4_l2", "gcn", 4, 2),           # Exp 3: thay đổi số lớp
    ("gat_k4_l3", "gat", 4, 3),           # Exp 4: GCN vs GAT
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_batches", type=int, default=None)
    p.add_argument("--only", type=str, default=None, help="Chỉ chạy 1 exp_name")
    cli = p.parse_args()

    for exp_name, gnn_type, k, num_layers in EXPERIMENTS:
        if cli.only and cli.only != exp_name:
            continue
        args = argparse.Namespace(
            gnn_type=gnn_type, k=k, num_layers=num_layers, embed_dim=128,
            epochs=cli.epochs, batch_size=cli.batch_size, lr=1e-3, weight_decay=1e-4,
            dropout=0.1, grad_clip=1.0, seed=42, num_workers=cli.num_workers,
            max_batches=cli.max_batches, exp_name=exp_name,
        )
        run_training(args)


if __name__ == "__main__":
    main()
