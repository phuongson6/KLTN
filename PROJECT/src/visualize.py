"""
visualize.py - Module trực quan hóa đồ thị k-NN trên ảnh thật (Sprint 2 & Sprint 5).

Phụ trách các hàm vẽ cạnh nối k-NN giữa các patch 4x4 trên lưới 8x8 (= 64 Nodes)
của ảnh CIFAR-10 (32x32x3), phục vụ kiểm chứng kết nối bộ phận vật thể và xuất hình
đưa vào báo cáo (300 dpi).
"""
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch


def node_to_center_xy(
    node_id: int,
    grid_size: int = 8,
    patch_size: int = 4,
) -> Tuple[float, float, int, int]:
    """Đổi chỉ số Node (0..63) sang tọa độ tâm (x, y) và vị trí lưới (row, col)."""
    assert 0 <= node_id < grid_size * grid_size, f"node_id={node_id} ngoài phạm vi [0, {grid_size * grid_size - 1}]"
    row = node_id // grid_size
    col = node_id % grid_size
    x = col * patch_size + (patch_size - 1) / 2.0
    y = row * patch_size + (patch_size - 1) / 2.0
    return x, y, row, col


def draw_knn_panel(
    ax: plt.Axes,
    img_np: np.ndarray,
    knn_idx_single: torch.Tensor,
    query_node: int,
    title: str,
    color: str = "#ff2e2e",
    patch_size: int = 4,
    grid_size: int = 8,
) -> List[int]:
    """
    Vẽ 1 ô minh họa kết nối từ query_node tới k láng giềng gần nhất trên ảnh 32x32.

    Input:
      - img_np        : mảng ảnh (32, 32, 3)
      - knn_idx_single: tensor chỉ số k-NN của 1 ảnh, shape (64, k)
      - query_node    : chỉ số node truy vấn (0..63)
    Output:
      - neighbors     : danh sách chỉ số k node láng giềng của query_node
    """
    assert knn_idx_single.ndim == 2 and knn_idx_single.size(0) == grid_size * grid_size, (
        f"knn_idx_single phải có shape ({grid_size * grid_size}, k), nhận {tuple(knn_idx_single.shape)}"
    )

    ax.imshow(img_np)

    for g in range(1, grid_size):
        ax.axhline(g * patch_size - 0.5, color="white", lw=0.5, alpha=0.4)
        ax.axvline(g * patch_size - 0.5, color="white", lw=0.5, alpha=0.4)

    qx, qy, qrow, qcol = node_to_center_xy(query_node, grid_size=grid_size, patch_size=patch_size)
    rect_q = mpatches.Rectangle(
        (qcol * patch_size - 0.5, qrow * patch_size - 0.5),
        patch_size,
        patch_size,
        linewidth=2.2,
        edgecolor=color,
        facecolor="none",
    )
    ax.add_patch(rect_q)
    ax.scatter([qx], [qy], c=color, s=55, zorder=5, edgecolors="black", linewidths=1)

    neighbors = knn_idx_single[query_node].tolist()
    for nb in neighbors:
        nx, ny, nrow, ncol = node_to_center_xy(nb, grid_size=grid_size, patch_size=patch_size)
        rect_n = mpatches.Rectangle(
            (ncol * patch_size - 0.5, nrow * patch_size - 0.5),
            patch_size,
            patch_size,
            linewidth=1.5,
            edgecolor="yellow",
            facecolor="none",
            linestyle="--",
        )
        ax.add_patch(rect_n)
        ax.plot([qx, nx], [qy, ny], color=color, lw=2.0, zorder=4)
        ax.scatter([nx], [ny], c="yellow", s=35, zorder=5, edgecolors="black", linewidths=0.8)

    ax.set_title(f"{title}\n-> nối với {neighbors}", fontsize=10)
    ax.axis("off")
    return neighbors


def _save_figure(fig: plt.Figure, save_path: str) -> str:
    """Lưu figure ra file với chuẩn 300 dpi cho báo cáo."""
    out_dir = os.path.dirname(save_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_knn_edges_single_image(
    img_np: np.ndarray,
    label_name: str,
    knn_idx_single: torch.Tensor,
    query_nodes: List[Tuple[int, str, str]],
    k: int,
    save_path: str,
    patch_size: int = 4,
    grid_size: int = 8,
) -> str:
    """Vẽ lưới 1 x M các cạnh nối k-NN cho M node đại diện trên cùng 1 bức ảnh."""
    ncols = len(query_nodes)
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))
    if ncols == 1:
        axes = [axes]

    for ax, (q_node, title, color) in zip(axes, query_nodes):
        draw_knn_panel(
            ax=ax,
            img_np=img_np,
            knn_idx_single=knn_idx_single,
            query_node=q_node,
            title=title,
            color=color,
            patch_size=patch_size,
            grid_size=grid_size,
        )

    fig.suptitle(
        f"Minh họa dựng đồ thị k-NN (k={k}) trên ảnh '{label_name}': "
        "Các mảnh cùng bộ phận tự động kết nối với nhau",
        fontsize=13,
        y=1.02,
    )
    return _save_figure(fig, save_path)


def plot_knn_k4_vs_k8(
    img_np: np.ndarray,
    label_name: str,
    knn_idx_k4: torch.Tensor,
    knn_idx_k8: torch.Tensor,
    query_nodes: List[Tuple[int, str, str]],
    save_path: str,
    patch_size: int = 4,
    grid_size: int = 8,
) -> str:
    """Vẽ lưới 2 x M đối sánh trực tiếp mật độ cạnh k=4 (hàng trên) và k=8 (hàng dưới)."""
    ncols = len(query_nodes)
    fig, axes = plt.subplots(2, ncols, figsize=(5 * ncols, 9.5))

    configs = [
        (0, knn_idx_k4, "k=4"),
        (1, knn_idx_k8, "k=8"),
    ]
    for row_idx, knn_single, k_tag in configs:
        for col_idx, (q_node, title, color) in enumerate(query_nodes):
            draw_knn_panel(
                ax=axes[row_idx, col_idx],
                img_np=img_np,
                knn_idx_single=knn_single,
                query_node=q_node,
                title=f"[{k_tag}] {title}",
                color=color,
                patch_size=patch_size,
                grid_size=grid_size,
            )

    fig.suptitle(
        f"So sánh đồ thị k-NN với k=4 (trên) và k=8 (dưới) trên ảnh '{label_name}': "
        "Tăng k mở rộng vùng liên kết nhưng dễ lan sang nền",
        fontsize=13,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_figure(fig, save_path)


def plot_knn_multi_class(
    samples: List[Tuple[np.ndarray, str, torch.Tensor, int, str, str]],
    k: int,
    save_path: str,
    patch_size: int = 4,
    grid_size: int = 8,
) -> str:
    """
    Vẽ lưới 1 x M cạnh nối k-NN trên nhiều lớp ảnh khác nhau của CIFAR-10.
    Mỗi phần tử trong samples: (img_np, label_name, knn_idx_single, query_node, subtitle, color).
    """
    ncols = len(samples)
    fig, axes = plt.subplots(1, ncols, figsize=(4.5 * ncols, 5))
    if ncols == 1:
        axes = [axes]

    for ax, (img_np, label_name, knn_single, q_node, subtitle, color) in zip(axes, samples):
        draw_knn_panel(
            ax=ax,
            img_np=img_np,
            knn_idx_single=knn_single,
            query_node=q_node,
            title=f"{label_name} - {subtitle}",
            color=color,
            patch_size=patch_size,
            grid_size=grid_size,
        )

    fig.suptitle(
        f"Trực quan hóa đồ thị k-NN (k={k}) trên nhiều lớp ảnh CIFAR-10",
        fontsize=13,
        y=1.02,
    )
    return _save_figure(fig, save_path)


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    facecolor: str,
    edgecolor: str,
) -> None:
    """Vẽ hộp khối chức năng với góc bo tròn cho sơ đồ kiến trúc."""
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=2.0,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h * 0.64,
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#1d2433",
        zorder=4,
    )
    ax.text(
        x + w / 2.0,
        y + h * 0.28,
        subtitle,
        ha="center",
        va="center",
        fontsize=8.8,
        color="#334155",
        zorder=4,
    )


def plot_model_architecture(
    save_path: str,
    embed_dim: int = 128,
    num_layers: int = 3,
    k: int = 4,
) -> str:
    """Vẽ sơ đồ khối kiến trúc tổng thể 5 bước của mô hình Vision GNN (300 dpi)."""
    fig, ax = plt.subplots(figsize=(16, 7.2))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    ax.text(
        8.0,
        6.8,
        f"Sơ đồ Kiến trúc Vision GNN (5 Bước) cho Phân loại Ảnh CIFAR-10 (k={k}, L={num_layers}, D={embed_dim})",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
    )

    # Hàng trên: Luồng 5 bước tổng thể
    blocks = [
        (0.3, 4.4, 2.2, 1.5, "Ảnh đầu vào\nCIFAR-10", "32×32 RGB\n(B, 3, 32, 32)", "#f1f5f9", "#475569"),
        (3.2, 4.4, 2.7, 1.5, "1. Patch Embedding", f"Lưới 8×8 (4×4 px)\nLinear(48→{embed_dim}) + Pos", "#dbeafe", "#2563eb"),
        (6.7, 4.4, 3.3, 1.5, f"2 & 3. {num_layers}× GNNBlock", f"Dynamic k-NN (k={k})\nGCN / GAT + FFN + Res", "#dcfce7", "#16a34a"),
        (10.8, 4.4, 2.2, 1.5, "4. Readout Layer", "Global Avg Pooling\nmean(dim=1)", "#fef3c7", "#d97706"),
        (13.6, 4.4, 2.1, 1.5, "5. MLP Head", "LayerNorm + Linear\n→ 10 lớp Softmax", "#ffe4e6", "#e11d48"),
    ]
    for x, y, w, h, title, sub, fc, ec in blocks:
        _draw_box(ax, x, y, w, h, title, sub, fc, ec)

    arrows = [
        (2.55, 5.15, 3.15, 5.15, "(B, 3, 32, 32)"),
        (5.95, 5.15, 6.65, 5.15, f"(B, 64, {embed_dim})"),
        (10.05, 5.15, 10.75, 5.15, f"(B, 64, {embed_dim})"),
        (13.05, 5.15, 13.55, 5.15, f"(B, {embed_dim})"),
    ]
    for x1, y1, x2, y2, lbl in arrows:
        x_mid = (x1 + x2) / 2.0
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", lw=1.8, color="#334155"),
        )
        ax.plot([x_mid, x_mid], [y1 + 0.08, 6.02], linestyle=":", linewidth=1.0, color="#64748b", zorder=2)
        ax.text(
            x_mid,
            6.15,
            lbl,
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color="#1e293b",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor="#cbd5e1", linewidth=0.9),
            zorder=5,
        )

    ax.text(14.65, 4.05, "Logits: (B, 10)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#be123c")

    # Khung phóng to chi tiết bên trong 1 khối GNNBlock
    detail_bg = mpatches.FancyBboxPatch(
        (1.0, 0.45),
        14.0,
        2.9,
        boxstyle="round,pad=0.05,rounding_size=0.12",
        facecolor="#f8fafc",
        edgecolor="#16a34a",
        linestyle="--",
        linewidth=1.5,
        zorder=1,
    )
    ax.add_patch(detail_bg)
    ax.text(
        8.0,
        3.08,
        "Chi tiết bên trong 1 khối GNNBlock (kế thừa cấu trúc Grapher + FFN của ViG)",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#15803d",
    )

    ax.annotate(
        "",
        xy=(8.35, 3.45),
        xytext=(8.35, 4.35),
        arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", lw=1.5, linestyle="--", color="#16a34a"),
    )

    inner_blocks = [
        (1.4, 1.15, 1.9, 1.25, "Pre-LayerNorm", f"Norm(X)\n(B, 64, {embed_dim})", "#e2e8f0", "#64748b"),
        (3.8, 1.15, 2.3, 1.25, f"Dynamic k-NN (k={k})", "cdist + topk\n→ knn_idx (B,64,k)", "#e0f2fe", "#0284c7"),
        (6.6, 1.15, 2.7, 1.25, "GNN + GELU + Res", "GCN (Baseline chính)\nhoặc GAT (4 heads)", "#dcfce7", "#16a34a"),
        (9.8, 1.15, 2.1, 1.25, "Pre-LayerNorm", f"Norm(Y)\n(B, 64, {embed_dim})", "#e2e8f0", "#64748b"),
        (12.4, 1.15, 2.3, 1.25, "FFN + Residual", f"{embed_dim}→{embed_dim * 2}→{embed_dim}\nChống Over-smooth", "#ede9fe", "#7c3aed"),
    ]
    for x, y, w, h, title, sub, fc, ec in inner_blocks:
        _draw_box(ax, x, y, w, h, title, sub, fc, ec)

    for (x1, x2) in [(3.35, 3.75), (6.15, 6.55), (9.35, 9.75), (11.95, 12.35)]:
        ax.annotate(
            "",
            xy=(x2, 1.77),
            xytext=(x1, 1.77),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.38", lw=1.6, color="#334155"),
        )

    # Hai đường Residual Connection
    ax.annotate(
        "+ Residual (X + Grapher)",
        xy=(9.55, 1.12),
        xytext=(5.5, 0.72),
        ha="center",
        va="center",
        fontsize=8.5,
        color="#15803d",
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", connectionstyle="angle,angleA=0,angleB=90,rad=6", lw=1.3, color="#16a34a"),
    )
    ax.annotate(
        "+ Residual (Y + FFN)",
        xy=(14.75, 1.12),
        xytext=(12.2, 0.72),
        ha="center",
        va="center",
        fontsize=8.5,
        color="#6d28d9",
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", connectionstyle="angle,angleA=0,angleB=90,rad=6", lw=1.3, color="#7c3aed"),
    )

    return _save_figure(fig, save_path)


def plot_overfit_check(
    histories: Dict[str, Dict[str, List[float]]],
    save_path: str,
) -> str:
    """Vẽ biểu đồ Loss và Accuracy của bài kiểm tra Overfit 1 Batch (Gate 2)."""
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"GCN": "#2563eb", "GAT": "#e11d48"}
    markers = {"GCN": "o", "GAT": "s"}

    for model_name, hist in histories.items():
        steps = list(range(1, len(hist["losses"]) + 1))
        c = colors.get(model_name, "#16a34a")
        mk = markers.get(model_name, "^")
        ax_loss.plot(
            steps,
            hist["losses"],
            label=f"{model_name} (cuối: {hist['losses'][-1]:.4f})",
            color=c,
            marker=mk,
            markevery=max(1, len(steps) // 6),
            lw=2.2,
        )
        ax_acc.plot(
            steps,
            hist["accs"],
            label=f"{model_name} (cuối: {hist['accs'][-1]:.1f}%)",
            color=c,
            marker=mk,
            markevery=max(1, len(steps) // 6),
            lw=2.2,
        )

    ax_loss.set_title("Hàm mất mát khi Overfit 1 Batch (64 ảnh)", fontsize=11.5, fontweight="bold")
    ax_loss.set_xlabel("Bước huấn luyện (Step)")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.45)
    ax_loss.legend()

    ax_acc.axhline(90.0, color="#16a34a", linestyle="--", lw=1.6, label="Ngưỡng đạt Gate 2 (90%)")
    ax_acc.set_title("Độ chính xác khi Overfit 1 Batch (64 ảnh)", fontsize=11.5, fontweight="bold")
    ax_acc.set_xlabel("Bước huấn luyện (Step)")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_ylim(0, 106)
    ax_acc.grid(True, linestyle="--", alpha=0.45)
    ax_acc.legend(loc="lower right")

    num_steps = len(next(iter(histories.values()))["losses"])
    fig.suptitle(
        f"Kiểm chứng Gate 2: Overfit 1 Batch ({num_steps} bước) - GCN (Baseline) & GAT (So sánh)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_figure(fig, save_path)


def plot_loss_accuracy_curves(
    logs_dict: Dict[str, dict],
    save_path: str,
    title: str = "Đường cong huấn luyện trên CIFAR-10 (50 epochs) — Nhóm GCN/GAT & GreedyViG",
) -> str:
    """
    Check 4.1: Vẽ 2 biểu đồ cạnh nhau (Train vs Val Loss, Train vs Val Accuracy)
    trên 50 epochs cho các mô hình tiêu biểu trên CIFAR-10 (300 dpi).
    """
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13.8, 5.4))
    palette = ["#2563eb", "#0891b2", "#dc2626", "#16a34a"]

    for (label, d), color in zip(logs_dict.items(), palette):
        h = d["history"]
        epochs = list(range(1, len(h["train_loss"]) + 1))
        ax_loss.plot(epochs, h["train_loss"], linestyle="--", lw=1.4, alpha=0.65, color=color)
        ax_loss.plot(epochs, h["val_loss"], linestyle="-", lw=2.2, color=color, label=f"{label} (cuối: {h['val_loss'][-1]:.3f})")

        ax_acc.plot(epochs, h["train_acc"], linestyle="--", lw=1.4, alpha=0.65, color=color)
        ax_acc.plot(epochs, h["val_acc"], linestyle="-", lw=2.2, color=color, label=f"{label} (best: {d['best_val_acc']:.2f}%)")

    # Chú thích nét đứt (Train) vs nét liền (Val)
    style_handles = [
        plt.Line2D([0], [0], color="#334155", lw=1.5, linestyle="--", label="Train (nét đứt)"),
        plt.Line2D([0], [0], color="#334155", lw=2.2, linestyle="-", label="Val/Test (nét liền)"),
    ]

    ax_loss.set_title("Hàm mất mát (Train vs Val Loss)", fontsize=11.8, fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.45)
    h1, l1 = ax_loss.get_legend_handles_labels()
    ax_loss.legend(h1 + style_handles, l1 + [h.get_label() for h in style_handles], fontsize=8.2, loc="upper right")

    ax_acc.set_title("Độ chính xác (Train vs Val Accuracy)", fontsize=11.8, fontweight="bold")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.grid(True, linestyle="--", alpha=0.45)
    ax_acc.legend(fontsize=8.2, loc="lower right")

    fig.suptitle(
        title,
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_figure(fig, save_path)


def plot_benchmark_comparison(
    cifar_rows: List[dict],
    a10_rows: List[dict],
    save_path: str,
) -> str:
    """
    So sánh 6 kiến trúc (Nhóm thuần đồ thị vs Nhóm lai CNN–GNN/Transformer)
    trên CIFAR-10 (Val Acc) và Animals-10 (Val Acc + Macro-F1) (300 dpi).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.9))
    color_graph = "#2563eb"
    color_hybrid = "#0d9488"
    color_f1 = "#f59e0b"

    # Panel 1: CIFAR-10
    labels_c = [r["label"] for r in cifar_rows][::-1]
    vals_c = [r["val_acc"] for r in cifar_rows][::-1]
    colors_c = [color_hybrid if r["family"] == "hybrid" else color_graph for r in cifar_rows][::-1]
    y_c = np.arange(len(labels_c))
    bars1 = ax1.barh(y_c, vals_c, height=0.58, color=colors_c, edgecolor="#1e293b", linewidth=0.6)
    ax1.set_yticks(y_c)
    ax1.set_yticklabels(labels_c, fontsize=10, fontweight="bold")
    ax1.set_xlim(70, 91.5)
    ax1.set_xlabel("Best Val Accuracy (%)")
    ax1.set_title("CIFAR-10 (32×32, patch 4×4, 64 nút)", fontsize=11.8, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.45)
    for bar, v in zip(bars1, vals_c):
        ax1.text(v + 0.35, bar.get_y() + bar.get_height() / 2.0, f"{v:.2f}%", va="center", fontsize=9.2, fontweight="bold", color="#0f172a")

    # Panel 2: Animals-10 (Val Acc & Macro-F1)
    labels_a = [r["label"] for r in a10_rows][::-1]
    accs_a = [r["val_acc"] for r in a10_rows][::-1]
    f1s_a = [r["macro_f1"] if r["macro_f1"] is not None else 0.0 for r in a10_rows][::-1]
    colors_a = [color_hybrid if r["family"] == "hybrid" else color_graph for r in a10_rows][::-1]
    y_a = np.arange(len(labels_a))
    bh = 0.35
    bars2_acc = ax2.barh(y_a + bh / 2.0, accs_a, height=bh, color=colors_a, edgecolor="#1e293b", linewidth=0.6)
    bars2_f1 = ax2.barh(y_a - bh / 2.0, f1s_a, height=bh, color=color_f1, alpha=0.9, edgecolor="#78350f", linewidth=0.6)
    ax2.set_yticks(y_a)
    ax2.set_yticklabels(labels_a, fontsize=10, fontweight="bold")
    ax2.set_xlim(60, 86.0)
    ax2.set_xlabel("Độ đo (%) — Val Acc & Macro-F1")
    ax2.set_title("Animals-10 (64×64, patch 8×8, lệch lớp ~3.3×)", fontsize=11.8, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    for bar, v in zip(bars2_acc, accs_a):
        ax2.text(v + 0.3, bar.get_y() + bar.get_height() / 2.0, f"{v:.2f}%", va="center", fontsize=8.3, fontweight="bold", color="#0f172a")
    for bar, v in zip(bars2_f1, f1s_a):
        ax2.text(v + 0.3, bar.get_y() + bar.get_height() / 2.0, f"F1 {v:.1f}%", va="center", fontsize=8.0, color="#92400e")

    legend_handles = [
        mpatches.Patch(facecolor=color_graph, edgecolor="#1e293b", label="Nhóm thuần đồ thị (Patch tuyến tính)"),
        mpatches.Patch(facecolor=color_hybrid, edgecolor="#1e293b", label="Nhóm lai CNN–GNN / Transformer"),
        mpatches.Patch(facecolor=color_f1, edgecolor="#78350f", label="Macro-F1 (Animals-10)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, fontsize=9.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "Tổng hợp so sánh 6 kiến trúc (50 epochs, huấn luyện từ đầu) trên CIFAR-10 & Animals-10",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    return _save_figure(fig, save_path)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: str,
    title: str = "Ma trận nhầm lẫn trên CIFAR-10 Test (10,000 ảnh)",
) -> str:
    """
    Check 4.2: Vẽ ma trận nhầm lẫn 10x10 bằng seaborn.heatmap, hiển thị cả số lượng & %.
    """
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm.astype(float), np.maximum(row_sums, 1)) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(10.2, 8.6))
    sns.heatmap(
        cm_pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0,
        vmax=100,
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        linecolor="#cbd5e1",
        cbar_kws={"label": "Tỷ lệ theo lớp thật (%)"},
        annot_kws={"size": 7.6},
        ax=ax,
    )
    ax.set_xlabel("Nhãn dự đoán (Predicted Label)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Nhãn thật (True Label)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(title, fontsize=12.4, fontweight="bold", pad=12)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", fontsize=9.5)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=9.5)
    fig.tight_layout()
    return _save_figure(fig, save_path)


def plot_graph_explainability(
    samples: List[dict],
    save_path: str,
    grid_size: int = 8,
    patch_size: int = 4,
    model_label: str = "GCN (k=8, L=3)",
) -> str:
    """
    Check 4.3: Diễn giải liên kết bộ phận k-NN của mô hình đã huấn luyện (mặc định GCN k=8, L=3).
    Mỗi hàng = 1 ảnh Test tiêu biểu:
      - Cột 1: Ảnh gốc + nhãn & xác suất Softmax
      - Cột 2: Cạnh Dynamic k-NN ở Tầng 1 (nông — theo màu sắc/kết cấu)
      - Cột 3: Cạnh Dynamic k-NN ở Tầng 3 (sâu — liên kết bộ phận ngữ nghĩa tầm xa)
    """
    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 3, figsize=(11.2, 3.65 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, s in enumerate(samples):
        img_np = s["img_np"]
        q = s["query_node"]
        ax0, ax1, ax2 = axes[r]

        ax0.imshow(img_np)
        ax0.set_title(
            f"Ảnh Test #{s['test_index']}: {s['class_name']}\n"
            f"Dự đoán: {s['pred_name']} ({s['confidence']:.1f}%)",
            fontsize=10.2,
            fontweight="bold",
        )
        ax0.axis("off")

        draw_knn_panel(
            ax1,
            img_np,
            s["knn_layer1"],
            query_node=q,
            title=f"Tầng 1 (nông) — Node đỏ #{q} → k=8",
            color="#f97316",
            patch_size=patch_size,
            grid_size=grid_size,
        )
        draw_knn_panel(
            ax2,
            img_np,
            s["knn_layer3"],
            query_node=q,
            title=f"Tầng 3 (sâu) — Node đỏ #{q} → k=8",
            color="#ef4444",
            patch_size=patch_size,
            grid_size=grid_size,
        )

    fig.suptitle(
        f"Diễn giải mô hình {model_label}: Tiến hóa đồ thị Dynamic k-NN từ Tầng 1 đến Tầng 3",
        fontsize=12.8,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.006,
        "Nhờ kết nối k-NN theo độ tương đồng đặc trưng, các bộ phận thuộc cùng vật thể dù cách xa nhau vẫn trao đổi được thông tin qua GNN, "
        "khắc phục điểm yếu cục bộ của CNN.",
        ha="center",
        fontsize=9.3,
        style="italic",
        color="#334155",
    )
    fig.tight_layout(rect=[0, 0.025, 1, 0.965])
    return _save_figure(fig, save_path)
