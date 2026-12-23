"""
evaluate_gate4.py - SPRINT 5 / GATE 4 (Phương án A: Trọng tâm phân loại con vật).

Chạy từ thư mục PROJECT/:
    python evaluate_gate4.py

Đầu ra bắt buộc (chạy ngay trên máy cá nhân):
    results/figures/loss_accuracy_curves_animals10.png (Animals-10: bài toán chính)
    results/figures/loss_accuracy_curves.png           (CIFAR-10: benchmark chuẩn)
    results/figures/benchmark_comparison_16exps.png    (So sánh 6 kiến trúc trên 2 bộ dữ liệu)
    results/figures/confusion_matrix.png               (GCN k=8, L=3 trên CIFAR-10 Test)
    results/figures/graph_explainability.png           (3 ảnh động vật: cat, horse, dog — không dùng airplane)
    results/logs/gate4_evaluation_summary.json         (Chỉ số + tách 6 lớp động vật vs 4 lớp phương tiện)

Đầu ra tự động bổ sung khi có dữ liệu Animals-10 trên đĩa / Kaggle:
    results/figures/confusion_matrix_animals10.png     (best_a10_gcn_k8_l3.pth & best_a10_sagvit_l3.pth)
    results/figures/graph_explainability_animals10.png (dog, cat, butterfly trên ảnh thật 64x64, patch 8x8)
"""
import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torchvision import datasets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset import (  # noqa: E402
    ANIMALS10_CLASSES,
    CKPT_DIR,
    CLASSES,
    DATA_DIR,
    FIG_DIR,
    RESULTS_DIR,
    find_animals10_dir,
    get_animals10_cached_transforms,
    get_dataloaders,
    get_transforms,
    load_or_build_animals10_cache,
    set_seed,
)
from src.train import build_model, compute_macro_f1  # noqa: E402
from src.visualize import (  # noqa: E402
    plot_benchmark_comparison,
    plot_confusion_matrix,
    plot_graph_explainability,
    plot_loss_accuracy_curves,
)

LOG_DIR = os.path.join(RESULTS_DIR, "logs")
CIFAR_ANIMALS = ["bird", "cat", "deer", "dog", "frog", "horse"]
CIFAR_VEHICLES = ["airplane", "automobile", "ship", "truck"]


def load_all_logs() -> Dict[str, dict]:
    logs: Dict[str, dict] = {}
    for path in sorted(glob.glob(os.path.join(LOG_DIR, "history_*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        logs[d["config"]["exp_name"]] = d
    return logs


def load_model_from_checkpoint(ckpt_path: str, device: torch.device) -> Tuple[torch.nn.Module, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = argparse.Namespace(**ckpt["config"])
    model = build_model(args).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def run_full_test_evaluation(
    model: torch.nn.Module,
    test_loader,
    class_names: List[str],
    device: torch.device,
) -> Dict:
    all_preds: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []
    all_probs: List[torch.Tensor] = []

    for images, labels in test_loader:
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=-1).cpu()
        preds = probs.argmax(dim=-1)
        all_preds.append(preds)
        all_targets.append(labels)
        all_probs.append(probs)

    preds_t = torch.cat(all_preds)
    targets_t = torch.cat(all_targets)
    probs_t = torch.cat(all_probs)

    acc = float((preds_t == targets_t).float().mean().item() * 100.0)
    macro_f1 = float(compute_macro_f1(preds_t, targets_t, num_classes=len(class_names)))
    cm = confusion_matrix(targets_t.numpy(), preds_t.numpy(), labels=list(range(len(class_names))))

    per_class_acc = {
        class_names[i]: round(float(cm[i, i] / max(1, cm[i].sum()) * 100.0), 2)
        for i in range(len(class_names))
    }

    conf_pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j:
                conf_pairs.append((int(cm[i, j]), class_names[i], class_names[j]))
    conf_pairs.sort(reverse=True)
    top5_pairs = [{"true": t, "pred": p, "count": cnt} for cnt, t, p in conf_pairs[:5]]

    return {
        "test_acc": round(acc, 2),
        "macro_f1": round(macro_f1, 2),
        "cm": cm,
        "per_class_acc": per_class_acc,
        "top5_confusions": top5_pairs,
        "preds": preds_t.numpy(),
        "targets": targets_t.numpy(),
        "probs": probs_t.numpy(),
    }


def split_cifar_animal_vs_vehicle(per_class_acc: Dict[str, float]) -> Dict[str, float]:
    """Tách trung bình 6 lớp động vật và 4 lớp phương tiện trên CIFAR-10."""
    animal_avg = sum(per_class_acc[c] for c in CIFAR_ANIMALS) / len(CIFAR_ANIMALS)
    vehicle_avg = sum(per_class_acc[c] for c in CIFAR_VEHICLES) / len(CIFAR_VEHICLES)
    return {
        "animal_6cls_avg_acc": round(animal_avg, 2),
        "vehicle_4cls_avg_acc": round(vehicle_avg, 2),
        "gap_vehicle_minus_animal": round(vehicle_avg - animal_avg, 2),
    }


@torch.no_grad()
def select_cifar_explainability_samples(
    model: torch.nn.Module,
    eval_res: Dict,
    target_classes: List[str],
    device: torch.device,
) -> List[dict]:
    """Chọn 1 ảnh động vật Test dự đoán đúng, tự tin cao cho mỗi lớp và trích xuất k-NN tầng 1 & tầng 3."""
    raw_test = datasets.CIFAR10(DATA_DIR, train=False, download=False)
    norm_tf = get_transforms(train=False)

    preds = eval_res["preds"]
    targets = eval_res["targets"]
    probs = eval_res["probs"]

    samples: List[dict] = []
    # 100% động vật: cat, horse, dog — node 27 nằm trung tâm vùng đầu/thân
    query_node_map = {"cat": 27, "horse": 27, "dog": 27}

    for cls_name in target_classes:
        cls_id = CLASSES.index(cls_name)
        mask = (targets == cls_id) & (preds == cls_id)
        candidates = np.where(mask)[0]
        assert len(candidates) > 0, f"Không tìm thấy mẫu dự đoán đúng cho lớp {cls_name}"
        confs = probs[candidates, cls_id]
        high_conf = candidates[confs > 0.85]
        chosen_idx = int(high_conf[np.argmax(probs[high_conf, cls_id])]) if len(high_conf) > 0 else int(candidates[np.argmax(confs)])

        pil_img, _ = raw_test[chosen_idx]
        img_np = np.asarray(pil_img, dtype=np.uint8)
        img_tensor = norm_tf(pil_img).unsqueeze(0).to(device)
        logits, graphs = model(img_tensor, return_graphs=True)
        pred_probs = torch.softmax(logits, dim=-1)[0]
        pred_id = int(pred_probs.argmax().item())

        samples.append({
            "class_name": cls_name,
            "pred_name": CLASSES[pred_id],
            "confidence": float(pred_probs[pred_id].item() * 100.0),
            "test_index": chosen_idx,
            "img_np": img_np,
            "query_node": query_node_map.get(cls_name, 27),
            "knn_layer1": graphs[0][0].cpu(),   # (64, k)
            "knn_layer3": graphs[-1][0].cpu(),  # (64, k)
        })
    return samples


@torch.no_grad()
def evaluate_animals10_if_available(device: torch.device) -> Optional[Dict]:
    """Tự động đánh giá & xuất Confusion Matrix + Explainability trên Animals-10 nếu dữ liệu sẵn có."""
    cache_path = os.path.join(DATA_DIR, "animals10_64.pt")
    root: Optional[str] = None
    try:
        root = find_animals10_dir()
    except FileNotFoundError:
        if not os.path.isfile(cache_path):
            print("[Info] Máy hiện chưa có dữ liệu Animals-10 -> bỏ qua confusion_matrix_animals10.png "
                  "và graph_explainability_animals10.png. Chạy `python evaluate_gate4.py` trên Kaggle "
                  "(có Add Input `alessiocorrado99/animals10`) để tự xuất 2 hình ảnh động vật 64x64 này!")
            return None

    if os.path.isfile(cache_path):
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        images = payload["images"].numpy()
        targets = payload["targets"].numpy()
    else:
        images, targets = load_or_build_animals10_cache(root=root, img_size=64)

    # Tái lập chính xác tập val Stratified 20% với seed=42
    rng = np.random.default_rng(42)
    val_indices: List[int] = []
    for cls_idx in np.unique(targets):
        cls_pos = np.where(targets == cls_idx)[0]
        rng.shuffle(cls_pos)
        n_val = max(1, int(round(len(cls_pos) * 0.2)))
        val_indices.extend(cls_pos[:n_val].tolist())
    val_indices.sort()

    from PIL import Image
    from torch.utils.data import DataLoader, Subset
    from src.dataset import CachedImageDataset

    eval_base = CachedImageDataset(images, targets, transform=get_animals10_cached_transforms(train=False, img_size=64))
    val_loader = DataLoader(Subset(eval_base, val_indices), batch_size=256, shuffle=False, num_workers=0)

    sag_model, _ = load_model_from_checkpoint(os.path.join(CKPT_DIR, "best_a10_sagvit_l3.pth"), device)
    sag_eval = run_full_test_evaluation(sag_model, val_loader, ANIMALS10_CLASSES, device)
    p_cm_sag = plot_confusion_matrix(
        sag_eval["cm"],
        ANIMALS10_CLASSES,
        os.path.join(FIG_DIR, "confusion_matrix_animals10.png"),
        title=f"Ma trận nhầm lẫn trên Animals-10 Test — SAG-ViT (L=3, 64×64)\nTest Acc: {sag_eval['test_acc']:.2f}% | Macro-F1: {sag_eval['macro_f1']:.2f}%",
    )
    print(f" [Đã lưu] {p_cm_sag}")

    gcn_model, _ = load_model_from_checkpoint(os.path.join(CKPT_DIR, "best_a10_gcn_k8_l3.pth"), device)
    gcn_eval = run_full_test_evaluation(gcn_model, val_loader, ANIMALS10_CLASSES, device)

    # Trích xuất 3 ảnh động vật 64x64 (dog, cat, butterfly) từ GCN (k=8, L=3)
    eval_tf = get_animals10_cached_transforms(train=False, img_size=64)
    exp_samples = []
    for cls_name in ["dog", "cat", "butterfly"]:
        cls_id = ANIMALS10_CLASSES.index(cls_name)
        mask = (gcn_eval["targets"] == cls_id) & (gcn_eval["preds"] == cls_id)
        candidates = np.where(mask)[0]
        if len(candidates) == 0:
            continue
        chosen_pos = int(candidates[np.argmax(gcn_eval["probs"][candidates, cls_id])])
        raw_idx = val_indices[chosen_pos]
        img_np = images[raw_idx]
        img_t = eval_tf(Image.fromarray(img_np)).unsqueeze(0).to(device)
        logits, graphs = gcn_model(img_t, return_graphs=True)
        probs = torch.softmax(logits, dim=-1)[0]
        pred_id = int(probs.argmax().item())
        exp_samples.append({
            "class_name": cls_name,
            "pred_name": ANIMALS10_CLASSES[pred_id],
            "confidence": float(probs[pred_id].item() * 100.0),
            "test_index": raw_idx,
            "img_np": img_np,
            "query_node": 27,
            "knn_layer1": graphs[0][0].cpu(),
            "knn_layer3": graphs[-1][0].cpu(),
        })

    if exp_samples:
        p_exp_a10 = plot_graph_explainability(
            exp_samples,
            os.path.join(FIG_DIR, "graph_explainability_animals10.png"),
            grid_size=8,
            patch_size=8,
            model_label="GCN (k=8, L=3) trên Animals-10",
        )
        print(f" [Đã lưu] {p_exp_a10}")

    return {
        "sagvit_l3": {
            "test_acc": sag_eval["test_acc"],
            "macro_f1": sag_eval["macro_f1"],
            "per_class_acc": sag_eval["per_class_acc"],
            "top5_confusions": sag_eval["top5_confusions"],
        },
        "gcn_k8_l3": {
            "test_acc": gcn_eval["test_acc"],
            "macro_f1": gcn_eval["macro_f1"],
            "per_class_acc": gcn_eval["per_class_acc"],
            "top5_confusions": gcn_eval["top5_confusions"],
        },
    }


def build_architecture_rows(logs: Dict[str, dict], dataset: str) -> List[dict]:
    """Lấy 6 kiến trúc đại diện (bản tốt nhất k=8 cho GCN) để so sánh sạch trên từng dataset."""
    prefix = "a10_" if dataset == "animals10" else ""
    specs = [
        (f"{prefix}greedyvig_l3", "GreedyViG", "hybrid"),
        (f"{prefix}sagvit_l3", "SAG-ViT", "hybrid"),
        (f"{prefix}vig_k8_l3", "ViG (k=8)", "graph"),
        (f"{prefix}gcn_k8_l3", "GCN (k=8)", "graph"),
        (f"{prefix}vihgnn_e16_l3", "ViHGNN (E=16)", "graph"),
        (f"{prefix}gat_k4_l3", "GAT (k=4)", "graph"),
    ]
    rows = []
    for exp_name, label, family in specs:
        d = logs[exp_name]
        rows.append({
            "exp_name": exp_name,
            "label": label,
            "family": family,
            "val_acc": float(d["best_val_acc"]),
            "macro_f1": float(d["best_macro_f1"]) if d.get("best_macro_f1") is not None else None,
            "params": int(d["params"]),
        })
    rows.sort(key=lambda r: r["val_acc"], reverse=True)
    return rows


def main() -> None:
    set_seed(42)
    os.makedirs(FIG_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logs = load_all_logs()
    ckpts = sorted(glob.glob(os.path.join(CKPT_DIR, "best_*.pth")))
    assert len(logs) >= 16, f"Kỳ vọng ít nhất 16 file history_*.json, thấy {len(logs)}"
    assert len(ckpts) >= 16, f"Kỳ vọng ít nhất 16 file best_*.pth, thấy {len(ckpts)}"
    print(f"[OK] Đã xác nhận đủ {len(logs)} logs & {len(ckpts)} checkpoints (device={device}).")

    # 1. Đường cong huấn luyện trên Animals-10 (bài toán chính — Phương án A)
    a10_curves = {
        "SAG-ViT (L=3) [Cao nhất]": logs["a10_sagvit_l3"],
        "GreedyViG (L=3)": logs["a10_greedyvig_l3"],
        "ViG (k=8, L=3)": logs["a10_vig_k8_l3"],
        "GCN (k=8, L=3) [Nhóm]": logs["a10_gcn_k8_l3"],
    }
    p_curves_a10 = plot_loss_accuracy_curves(
        a10_curves,
        os.path.join(FIG_DIR, "loss_accuracy_curves_animals10.png"),
        title="Đường cong huấn luyện trên Animals-10 (50 epochs, 64×64) — Bài toán phân loại động vật",
    )
    print(f" [Đã lưu] {p_curves_a10}")

    # 2. Đánh giá chi tiết best_gcn_k8_l3.pth & best_greedyvig_l3.pth trên CIFAR-10 Test (benchmark chuẩn)
    _, test_loader = get_dataloaders(batch_size=256, num_workers=0, dataset="cifar10")

    gcn_model, gcn_ckpt = load_model_from_checkpoint(os.path.join(CKPT_DIR, "best_gcn_k8_l3.pth"), device)
    gcn_eval = run_full_test_evaluation(gcn_model, test_loader, CLASSES, device)
    gcn_split = split_cifar_animal_vs_vehicle(gcn_eval["per_class_acc"])
    print(f"[GCN k=8, L=3] Test Acc: {gcn_eval['test_acc']:.2f}% (log: {gcn_ckpt['best_val_acc']:.2f}%) | "
          f"Macro-F1: {gcn_eval['macro_f1']:.2f}% | Động vật: {gcn_split['animal_6cls_avg_acc']:.2f}% | "
          f"Phương tiện: {gcn_split['vehicle_4cls_avg_acc']:.2f}%")

    gvig_model, gvig_ckpt = load_model_from_checkpoint(os.path.join(CKPT_DIR, "best_greedyvig_l3.pth"), device)
    gvig_eval = run_full_test_evaluation(gvig_model, test_loader, CLASSES, device)
    gvig_split = split_cifar_animal_vs_vehicle(gvig_eval["per_class_acc"])
    print(f"[GreedyViG L=3] Test Acc: {gvig_eval['test_acc']:.2f}% (log: {gvig_ckpt['best_val_acc']:.2f}%) | "
          f"Macro-F1: {gvig_eval['macro_f1']:.2f}% | Động vật: {gvig_split['animal_6cls_avg_acc']:.2f}% | "
          f"Phương tiện: {gvig_split['vehicle_4cls_avg_acc']:.2f}%")

    # 3. Xuất đường cong CIFAR-10 (đối chiếu benchmark)
    curves_subset = {
        "GCN (k=8, L=3)": logs["gcn_k8_l3"],
        "GCN (k=4, L=3) [Baseline]": logs["gcn_k4_l3_baseline"],
        "GAT (k=4, L=3)": logs["gat_k4_l3"],
        "GreedyViG (L=3) [Cao nhất]": logs["greedyvig_l3"],
    }
    p_curves = plot_loss_accuracy_curves(curves_subset, os.path.join(FIG_DIR, "loss_accuracy_curves.png"))
    print(f" [Đã lưu] {p_curves}")

    # 4. Xuất so sánh 6 kiến trúc trên CIFAR-10 & Animals-10
    cifar_rows = build_architecture_rows(logs, "cifar10")
    for r in cifar_rows:
        if r["exp_name"] == "gcn_k8_l3":
            r["macro_f1"] = gcn_eval["macro_f1"]
    a10_rows = build_architecture_rows(logs, "animals10")
    p_bench = plot_benchmark_comparison(cifar_rows, a10_rows, os.path.join(FIG_DIR, "benchmark_comparison_16exps.png"))
    print(f" [Đã lưu] {p_bench}")

    # 5. Confusion Matrix 10x10 của mô hình chính GCN (k=8, L=3) trên CIFAR-10 Test
    p_cm = plot_confusion_matrix(
        gcn_eval["cm"],
        CLASSES,
        os.path.join(FIG_DIR, "confusion_matrix.png"),
        title=f"Ma trận nhầm lẫn trên CIFAR-10 Test (10,000 ảnh) — GCN (k=8, L=3)\n"
              f"Test Acc: {gcn_eval['test_acc']:.2f}% | Macro-F1: {gcn_eval['macro_f1']:.2f}%",
    )
    print(f" [Đã lưu] {p_cm}")

    # 6. Diễn giải cạnh k-NN tầng 1 vs tầng 3 — 100% ĐỘNG VẬT (cat, horse, dog; bỏ airplane)
    exp_samples = select_cifar_explainability_samples(
        gcn_model, gcn_eval, target_classes=["cat", "horse", "dog"], device=device
    )
    p_exp = plot_graph_explainability(
        exp_samples,
        os.path.join(FIG_DIR, "graph_explainability.png"),
        grid_size=8,
        patch_size=4,
        model_label="GCN (k=8, L=3)",
    )
    print(f" [Đã lưu] {p_exp}")

    # 7. Tự động chạy thêm trên Animals-10 nếu máy có sẵn ảnh / cache
    a10_eval_summary = evaluate_animals10_if_available(device)

    # 8. Lưu JSON tóm tắt Gate 4
    summary_out = {
        "focus": "Option A — Animals-10 (primary animal classification), CIFAR-10 (standard benchmark)",
        "gcn_k8_l3_test": {
            "test_acc": gcn_eval["test_acc"],
            "macro_f1": gcn_eval["macro_f1"],
            "animal_vs_vehicle": gcn_split,
            "per_class_acc": gcn_eval["per_class_acc"],
            "top5_confusions": gcn_eval["top5_confusions"],
        },
        "greedyvig_l3_test": {
            "test_acc": gvig_eval["test_acc"],
            "macro_f1": gvig_eval["macro_f1"],
            "animal_vs_vehicle": gvig_split,
            "per_class_acc": gvig_eval["per_class_acc"],
            "top5_confusions": gvig_eval["top5_confusions"],
        },
        "explainability_samples_cifar_animals": [
            {
                "class_name": s["class_name"],
                "test_index": s["test_index"],
                "confidence": round(s["confidence"], 2),
                "query_node": s["query_node"],
                "layer1_neighbors": s["knn_layer1"][s["query_node"]].tolist(),
                "layer3_neighbors": s["knn_layer3"][s["query_node"]].tolist(),
            }
            for s in exp_samples
        ],
        "animals10_detailed_eval": a10_eval_summary,
    }
    out_json = os.path.join(LOG_DIR, "gate4_evaluation_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_out, f, ensure_ascii=False, indent=2)
    print(f" [Đã lưu] {out_json}")
    print("\n>>> GATE 4 (PHƯƠNG ÁN A) HOÀN TẤT!")


if __name__ == "__main__":
    main()
