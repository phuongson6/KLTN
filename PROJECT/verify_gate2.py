"""
verify_gate2.py - SPRINT 3 / GATE 2: Kiểm thử Kiến trúc Vision GNN & Overfit 1 Batch.

Kiểm tra đủ 3 tiêu chí bắt buộc của Chốt chặn 2 (4.0 điểm):
  - Check 2.1: Truyền batch giả (4, 3, 32, 32) -> logits (4, 10), kiểm tra cả GCN & GAT,
               k=4 & k=8, dynamic_graph=True/False, return_graphs=True, gradient flow & số tham số.
  - Check 2.2: Xác nhận hàm knn_graph_construction chọn đúng k nút khoảng cách Euclidean nhỏ nhất.
  - Check 2.3: Chạy Overfit 1 Batch (64 ảnh CIFAR-10 thật, 50 bước) cho cả GCN và GAT:
               Loss giảm mạnh về gần 0 và Accuracy đạt > 90%.
  - Xuất 2 ảnh 300 dpi vào PROJECT/results/figures/:
      + architecture_diagram.png
      + gate2_overfit_check.png

Chạy:  python verify_gate2.py   (đứng trong thư mục PROJECT/)
"""
import os
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

from src.dataset import DATA_DIR, FIG_DIR, get_transforms, set_seed
from src.graph_builder import knn_graph_construction
from src.model import VisionGNN, count_parameters
from src.visualize import plot_model_architecture, plot_overfit_check


def run_check_2_1() -> None:
    print("=" * 68)
    print(" [CHECK 2.1] KIỂM THỬ CHIỀU TENSOR, GRADIENT & THAM SỐ VISION GNN")
    print("=" * 68)

    dummy_img = torch.randn(4, 3, 32, 32)

    # Kiểm thử đúng đoạn code mẫu trong QUY_TAC_CODE_VA_CHECKLIST.md
    model = VisionGNN(patch_size=4, embed_dim=128, num_layers=3, k=4, num_classes=10)
    out = model(dummy_img)
    assert out.shape == (4, 10), f"Sai shape đầu ra: {out.shape}"
    print(f" [OK] Baseline GCN (4, 3, 32, 32) -> {tuple(out.shape)}")

    # Kiểm tra cả 4 cấu hình thực nghiệm (GCN/GAT x k=4/8) + static graph + gradient flow
    print("-" * 68)
    print(f" {'Mô hình':<10} {'k':<4} {'Layers':<8} {'Dynamic':<9} {'Shape out':<14} {'Tham số'}")
    print("-" * 68)
    for gnn_type in ("gcn", "gat"):
        for k in (4, 8):
            m = VisionGNN(
                patch_size=4,
                embed_dim=128,
                num_layers=3,
                k=k,
                num_classes=10,
                gnn_type=gnn_type,
                num_heads=4,
                dropout=0.1,
                dynamic_graph=True,
            )
            logits, graphs = m(dummy_img, return_graphs=True)
            assert logits.shape == (4, 10), f"Sai shape logits cho {gnn_type}, k={k}"
            assert len(graphs) == 3 and all(g.shape == (4, 64, k) for g in graphs)

            # Kiểm tra dòng chảy gradient không bị đứt hoặc NaN
            loss = logits.sum()
            loss.backward()
            for name, param in m.named_parameters():
                if param.requires_grad:
                    assert param.grad is not None, f"Gradient None tại {name}"
                    assert torch.isfinite(param.grad).all(), f"Gradient NaN/Inf tại {name}"

            params = count_parameters(m)
            print(f" {gnn_type.upper():<10} {k:<4} {3:<8} {'True':<9} {str(tuple(logits.shape)):<14} {params:,}")

    # Kiểm thử thêm chế độ Static Graph (dynamic_graph=False)
    m_static = VisionGNN(gnn_type="gcn", k=4, num_layers=3, dynamic_graph=False)
    logits_s, graphs_s = m_static(dummy_img, return_graphs=True)
    assert logits_s.shape == (4, 10)
    assert torch.equal(graphs_s[0], graphs_s[1]) and torch.equal(graphs_s[1], graphs_s[2])
    print(" [OK] Chế độ Static Graph (dynamic_graph=False) & Dynamic Graph đều hoạt động chuẩn!\n")


def run_check_2_2() -> None:
    print("=" * 68)
    print(" [CHECK 2.2] KIỂM TRA KHOẢNG CÁCH EUCLIDEAN TRONG k-NN (NHỎ NHẤT)")
    print("=" * 68)

    set_seed(42)
    nodes = torch.randn(2, 64, 128)
    dist_full = torch.cdist(nodes, nodes, p=2.0)  # (2, 64, 64)
    eye = torch.eye(64, dtype=torch.bool).unsqueeze(0)
    dist_full = dist_full.masked_fill(eye, float("inf"))

    for k in (4, 8):
        knn_idx, knn_dist = knn_graph_construction(nodes, k=k, return_dist=True)
        max_selected = knn_dist.max(dim=-1).values  # (2, 64)

        mask_selected = torch.zeros_like(dist_full, dtype=torch.bool)
        mask_selected.scatter_(-1, knn_idx, True)
        mask_unselected = (~mask_selected) & (~eye)
        min_unselected = dist_full.masked_fill(~mask_unselected, float("inf")).min(dim=-1).values

        assert (max_selected <= min_unselected + 1e-6).all(), f"Lỗi k-NN không lấy đúng k khoảng cách nhỏ nhất (k={k})!"
        print(f" [OK] k={k}: Khoảng cách lớn nhất trong k-NN luôn <= khoảng cách nhỏ nhất ngoài k-NN.")
    print()


def overfit_single_batch(
    gnn_type: str,
    images: torch.Tensor,
    labels: torch.Tensor,
    steps: int = 50,
    lr: float = 1e-3,
) -> Dict[str, List[float]]:
    """Huấn luyện lặp lại trên đúng 1 batch 64 ảnh để kiểm chứng khả năng hội tụ của mô hình."""
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = images.to(device)
    labels = labels.to(device)

    model = VisionGNN(
        img_size=32,
        patch_size=4,
        in_channels=3,
        embed_dim=128,
        num_layers=3,
        k=4,
        num_classes=10,
        gnn_type=gnn_type,
        num_heads=4,
        dropout=0.0,
        dynamic_graph=True,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()

    losses: List[float] = []
    accs: List[float] = []

    model.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        preds = logits.argmax(dim=-1)
        acc = (preds == labels).float().mean().item() * 100.0
        losses.append(float(loss.item()))
        accs.append(float(acc))

        if step in (1, 10, 20, 30, 40, steps):
            print(f"   [{gnn_type.upper()}] Step {step:>2}/{steps} | Loss: {loss.item():.4f} | Acc: {acc:6.2f}%")

    return {"losses": losses, "accs": accs}


def run_check_2_3() -> Dict[str, Dict[str, List[float]]]:
    print("=" * 68)
    print(" [CHECK 2.3] SANITY CHECK: OVERFIT 1 BATCH (64 ẢNH CIFAR-10, 50 BƯỚC)")
    print("=" * 68)

    test_set = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=get_transforms(train=False))
    loader = DataLoader(test_set, batch_size=64, shuffle=False)
    images, labels = next(iter(loader))
    assert images.shape == (64, 3, 32, 32) and labels.shape == (64,)

    histories: Dict[str, Dict[str, List[float]]] = {}
    for gnn_type in ("gcn", "gat"):
        print(f"\n>> Đang kiểm tra hội tụ 1 batch cho mô hình {gnn_type.upper()} (k=4, 3 layers):")
        hist = overfit_single_batch(gnn_type=gnn_type, images=images, labels=labels, steps=50, lr=1e-3)
        final_loss = hist["losses"][-1]
        final_acc = hist["accs"][-1]
        assert final_acc > 90.0, f"{gnn_type.upper()} chỉ đạt {final_acc:.2f}% (yêu cầu > 90%)!"
        assert final_loss < 0.4, f"{gnn_type.upper()} có final_loss={final_loss:.4f} (yêu cầu < 0.4)!"
        print(f" [OK] {gnn_type.upper()} ĐẠT GATE 2: Loss={final_loss:.4f}, Accuracy={final_acc:.2f}% (> 90%)")
        histories[gnn_type.upper()] = hist

    return histories


def main() -> None:
    set_seed(42)
    os.makedirs(FIG_DIR, exist_ok=True)

    run_check_2_1()
    run_check_2_2()
    histories = run_check_2_3()

    print("\n" + "=" * 68)
    print(" XUẤT HÌNH KIỂM CHỨNG GATE 2 & SƠ ĐỒ KIẾN TRÚC (300 DPI)")
    print("=" * 68)
    out_overfit = plot_overfit_check(
        histories=histories,
        save_path=os.path.join(FIG_DIR, "gate2_overfit_check.png"),
    )
    out_arch = plot_model_architecture(
        save_path=os.path.join(FIG_DIR, "architecture_diagram.png"),
        embed_dim=128,
        num_layers=3,
        k=4,
    )
    print(f" [Đã lưu] {out_overfit}")
    print(f" [Đã lưu] {out_arch}")
    print("\n>>> GATE 2 HOÀN THÀNH XUẤT SẮC: Sẵn sàng sang Sprint 4 (Huấn luyện trên Kaggle)!")


if __name__ == "__main__":
    main()
