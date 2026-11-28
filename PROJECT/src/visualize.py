"""
visualize.py - Module trực quan hóa đồ thị k-NN trên ảnh thật (Sprint 2 & Sprint 5).

Phụ trách các hàm vẽ cạnh nối k-NN giữa các patch 4x4 trên lưới 8x8 (= 64 Nodes)
của ảnh CIFAR-10 (32x32x3), phục vụ kiểm chứng kết nối bộ phận vật thể và xuất hình
đưa vào báo cáo (300 dpi).
"""
import os
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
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
