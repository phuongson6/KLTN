"""
knn_graph_demo.py - SPRINT 2: Kiểm thử Patch Embedding & Trực quan hóa Đồ thị k-NN

Việc script làm:
  1. Kiểm thử tự động (Unit Test) chiều Tensor của Bước 1 (PatchEmbedding)
     và Bước 2 (knn_graph_construction, knn_to_adj_matrix, knn_to_attention_mask) với k=4 và k=8.
  2. Gọi module trực quan hóa src/visualize.py xuất 3 hình (300 dpi) vào PROJECT/results/figures/:
     - knn_edges_demo.png      : 3 Node đại diện trên ảnh con ngựa (idx=7, k=4)
     - knn_k4_vs_k8_demo.png   : Đối sánh k=4 vs k=8 trên ảnh con ngựa (idx=7)
     - knn_multiclass_demo.png : Minh họa k=4 trên 4 lớp (horse, airplane, cat, ship)

Chạy:  python knn_graph_demo.py   (đứng trong thư mục PROJECT/)
"""
import os

import numpy as np
import torch

from src.dataset import CLASSES, FIG_DIR, get_raw_datasets, set_seed
from src.graph_builder import (
    PatchEmbedding,
    knn_graph_construction,
    knn_to_adj_matrix,
    knn_to_attention_mask,
)
from src.visualize import (
    plot_knn_edges_single_image,
    plot_knn_k4_vs_k8,
    plot_knn_multi_class,
)

PATCH_SIZE = 4
GRID_SIZE = 32 // PATCH_SIZE  # 8


def run_shape_tests() -> None:
    print("=" * 60)
    print(" [1/2] KIỂM THỬ CHIỀU TENSOR (SPRINT 2 - TENSOR CONTRACT)")
    print("=" * 60)

    B, C, H, W = 4, 3, 32, 32
    embed_dim = 128
    dummy_images = torch.randn(B, C, H, W)

    # Bước 1: Patch Embedding
    patch_embed = PatchEmbedding(img_size=32, patch_size=4, in_channels=3, embed_dim=embed_dim)
    nodes = patch_embed(dummy_images)
    print(f" Input ảnh        : {tuple(dummy_images.shape)}  (B, C, H, W)")
    print(f" Sau Bước 1 (Node): {tuple(nodes.shape)}    (B, N=64, D=128)")
    assert nodes.shape == (B, 64, embed_dim), "Sai shape ở Bước 1!"

    # Bước 2: k-NN Graph Construction & Chuyển đổi Adjacency / Attention Mask với k=4 và k=8
    for k in (4, 8):
        knn_idx, knn_dist = knn_graph_construction(nodes, k=k, return_dist=True)
        print(f" Sau Bước 2 (k={k}) : knn_idx={tuple(knn_idx.shape)}, knn_dist={tuple(knn_dist.shape)}")
        assert knn_idx.shape == (B, 64, k), f"Sai shape knn_idx với k={k}!"
        # Kiểm tra không có node nào tự nối với chính nó
        node_ids = torch.arange(64).view(1, 64, 1)
        assert not (knn_idx == node_ids).any(), "Lỗi: Có node tự nối với chính nó!"

        adj = knn_to_adj_matrix(knn_idx, num_nodes=64)
        assert adj.shape == (B, 64, 64), f"Sai shape adj với k={k}!"
        assert torch.allclose(adj, adj.transpose(1, 2), atol=1e-6), "Ma trận kề GCN chưa đối xứng!"
        assert torch.isfinite(adj).all() and (adj.sum(dim=-1) > 0).all(), "Ma trận kề GCN có giá trị bất thường!"

        attn_mask = knn_to_attention_mask(knn_idx, num_nodes=64)
        assert attn_mask.shape == (B, 64, 64) and attn_mask.dtype == torch.bool, "Sai shape/dtype attn_mask!"
        assert attn_mask.diagonal(dim1=1, dim2=2).all(), "Thiếu self-loop trong attn_mask!"
        assert (attn_mask.sum(dim=-1) == k + 1).all(), f"Mỗi nút phải nối đúng k+1={k+1} vị trí!"
        print(f"   -> adj={tuple(adj.shape)} (sym/norm OK), attn_mask={tuple(attn_mask.shape)} (k+1={k+1} OK)")

    print("-" * 60)
    print(" [OK] Tất cả bài test Bước 1 & Bước 2 đều ĐẠT chuẩn!\n")


def _compute_raw_knn(patch_embed: PatchEmbedding, pil_img, k: int):
    """Tách mảng ảnh uint8 (32, 32, 3) và dựng đồ thị k-NN từ 64 raw patches (1, 64, 48)."""
    img_np = np.array(pil_img)
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    with torch.no_grad():
        raw_patches = patch_embed.extract_raw_patches(img_tensor)
        knn_single = knn_graph_construction(raw_patches, k=k)[0]  # (64, k)
    return img_np, knn_single


def _find_first_class_index(targets: list, class_name: str) -> int:
    """Tìm chỉ số ảnh đầu tiên thuộc lớp class_name trong tập dữ liệu."""
    target_id = CLASSES.index(class_name)
    return next(i for i, lbl in enumerate(targets) if lbl == target_id)


def visualize_knn_on_image(idx: int = 7, k: int = 4) -> None:
    print("=" * 60)
    print(" [2/2] TRỰC QUAN HÓA CẠNH NỐI k-NN TRÊN ẢNH THẬT")
    print("=" * 60)

    train_set, _ = get_raw_datasets()
    patch_embed = PatchEmbedding(
        img_size=32,
        patch_size=PATCH_SIZE,
        in_channels=3,
        embed_dim=128,
        use_pos_embed=False,
    )
    os.makedirs(FIG_DIR, exist_ok=True)

    # 1. Ảnh con ngựa (idx=7): 3 Node đại diện với k=4 -> knn_edges_demo.png
    pil_img, label = train_set[idx]
    img_np, knn_k4 = _compute_raw_knn(patch_embed, pil_img, k=k)
    _, knn_k8 = _compute_raw_knn(patch_embed, pil_img, k=8)

    query_nodes = [
        (10, "Node 10 (Cổ ngựa)", "#ff2e2e"),
        (20, "Node 20 (Thân ngựa)", "#ff9f1c"),
        (58, "Node 58 (Nền cỏ)", "#2ec4b6"),
    ]
    out_edges = plot_knn_edges_single_image(
        img_np=img_np,
        label_name=CLASSES[label],
        knn_idx_single=knn_k4,
        query_nodes=query_nodes,
        k=k,
        save_path=os.path.join(FIG_DIR, "knn_edges_demo.png"),
        patch_size=PATCH_SIZE,
        grid_size=GRID_SIZE,
    )
    print(f" [Đã lưu] {out_edges}")

    # 2. Đối sánh k=4 vs k=8 trên cùng ảnh con ngựa -> knn_k4_vs_k8_demo.png
    out_cmp = plot_knn_k4_vs_k8(
        img_np=img_np,
        label_name=CLASSES[label],
        knn_idx_k4=knn_k4,
        knn_idx_k8=knn_k8,
        query_nodes=query_nodes,
        save_path=os.path.join(FIG_DIR, "knn_k4_vs_k8_demo.png"),
        patch_size=PATCH_SIZE,
        grid_size=GRID_SIZE,
    )
    print(f" [Đã lưu] {out_cmp}")

    # 3. Trực quan hóa đa lớp CIFAR-10 -> knn_multiclass_demo.png
    class_specs = [
        ("horse", idx, 20, "Node 20 (Thân)", "#ff2e2e"),
        ("airplane", _find_first_class_index(train_set.targets, "airplane"), 27, "Node 27 (Thân)", "#3a86ff"),
        ("cat", _find_first_class_index(train_set.targets, "cat"), 27, "Node 27 (Thân)", "#ff9f1c"),
        ("ship", _find_first_class_index(train_set.targets, "ship"), 51, "Node 51 (Thân)", "#2ec4b6"),
    ]
    multi_samples = []
    for cls_name, sample_idx, q_node, subtitle, color in class_specs:
        c_pil, c_lbl = train_set[sample_idx]
        c_img, c_knn = _compute_raw_knn(patch_embed, c_pil, k=k)
        multi_samples.append((c_img, CLASSES[c_lbl], c_knn, q_node, subtitle, color))

    out_multi = plot_knn_multi_class(
        samples=multi_samples,
        k=k,
        save_path=os.path.join(FIG_DIR, "knn_multiclass_demo.png"),
        patch_size=PATCH_SIZE,
        grid_size=GRID_SIZE,
    )
    print(f" [Đã lưu] {out_multi}")
    print("\n>>> SPRINT 2 HOÀN TẤT (Sơn + Nhi): Đã xuất đủ 3 ảnh trực quan hóa k-NN!")


if __name__ == "__main__":
    set_seed(42)
    run_shape_tests()
    visualize_knn_on_image(idx=7, k=4)
