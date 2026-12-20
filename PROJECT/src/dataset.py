"""
dataset.py - Tải và chuẩn bị dữ liệu CIFAR-10 & Animals-10 (Sprint 1 -> mở rộng đa tập dữ liệu).

Hỗ trợ song song 2 bộ dữ liệu trên cùng chuẩn 10 lớp, 64 nút đồ thị (lưới 8x8):
  - CIFAR-10   : 32x32, patch 4x4 (50.000 train / 10.000 test, cân bằng 5.000 ảnh/lớp)
  - Animals-10 : 64x64, patch 8x8 (mặc định; hỗ trợ 128x128/patch 16x16),
                 ~26.179 ảnh thật 10 lớp động vật (Kaggle: alessiocorrado99/animals10),
                 chia Stratified 80% Train / 20% Test cố định theo seed=42.
"""
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Đường dẫn gốc: PROJECT/
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Tự nhận biết môi trường: Kaggle (có GPU, chạy huấn luyện) hay máy cá nhân
IS_KAGGLE = os.path.exists("/kaggle/working")
if IS_KAGGLE:
    # /kaggle/working là thư mục ghi được; file ở đây hiện trong tab Output để tải về
    DATA_DIR = "/kaggle/working/data"
    RESULTS_DIR = "/kaggle/working/results"
else:
    DATA_DIR = os.path.join(PROJECT_ROOT, "data")
    RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

FIG_DIR = os.path.join(RESULTS_DIR, "figures")
CKPT_DIR = os.path.join(RESULTS_DIR, "checkpoints")

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

# Ánh xạ 10 thư mục tiếng Ý của Animals-10 (thứ tự alphabet của ImageFolder) sang tiếng Anh
ANIMALS10_IT_TO_EN: Dict[str, str] = {
    "cane": "dog",
    "cavallo": "horse",
    "elefante": "elephant",
    "farfalla": "butterfly",
    "gallina": "chicken",
    "gatto": "cat",
    "mucca": "cow",
    "pecora": "sheep",
    "ragno": "spider",
    "scoiattolo": "squirrel",
}
ANIMALS10_CLASSES: List[str] = [ANIMALS10_IT_TO_EN[k] for k in sorted(ANIMALS10_IT_TO_EN.keys())]

# Cấu hình mặc định (img_size, patch_size) -> giữ nguyên lưới 8x8 = 64 nút đồ thị
DATASET_DEFAULTS: Dict[str, Tuple[int, int]] = {
    "cifar10": (32, 4),
    "animals10": (64, 8),
}

# Giá trị trung bình / độ lệch chuẩn của CIFAR-10 và ảnh tự nhiên (ImageNet)
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int = 42) -> None:
    """Cố định seed để kết quả chạy lại giống nhau (Reproducibility)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_class_names(dataset: str = "cifar10") -> List[str]:
    """Trả về danh sách tên 10 lớp theo tên bộ dữ liệu."""
    ds = dataset.lower()
    if ds == "cifar10":
        return list(CLASSES)
    if ds == "animals10":
        return list(ANIMALS10_CLASSES)
    raise ValueError(f"dataset không hỗ trợ: '{dataset}'. Chọn 'cifar10' hoặc 'animals10'.")


def get_transforms(train: bool = True):
    """Transform chuẩn cho CIFAR-10 (32x32)."""
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ])
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])


def get_animals10_transforms(train: bool = True, img_size: int = 64):
    """Transform cho Animals-10 (resize về img_size x img_size, mặc định 64x64)."""
    if train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomCrop(img_size, padding=max(4, img_size // 8)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def find_animals10_dir(data_dir: Optional[str] = None) -> str:
    """Tự động dò thư mục raw-img của Animals-10 trên Kaggle hoặc máy cá nhân."""
    candidates: List[str] = []
    if data_dir is not None:
        candidates.append(data_dir)
        candidates.append(os.path.join(data_dir, "raw-img"))
    candidates.extend([
        "/kaggle/input/animals10/raw-img",
        "/kaggle/input/datasets/alessiocorrado99/animals10/raw-img",
        os.path.join(DATA_DIR, "animals10", "raw-img"),
    ])

    for path in candidates:
        if os.path.isdir(path):
            subdirs = {d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))}
            if subdirs & set(ANIMALS10_IT_TO_EN.keys()) or len(subdirs) == 10:
                return path

    raise FileNotFoundError(
        "Không tìm thấy thư mục Animals-10 (raw-img). "
        "Trên Kaggle: bấm 'Add Input' -> tìm 'alessiocorrado99/animals10'. "
        "Trên máy cá nhân: đặt dữ liệu tại PROJECT/data/animals10/raw-img hoặc truyền --data_dir."
    )


def get_raw_datasets():
    """Tập dữ liệu thô CIFAR-10 (chưa transform) - dùng cho thống kê và vẽ hình."""
    train_set = datasets.CIFAR10(DATA_DIR, train=True, download=True)
    test_set = datasets.CIFAR10(DATA_DIR, train=False, download=True)
    return train_set, test_set


def get_animals10_dataloaders(
    batch_size: int = 128,
    num_workers: int = 2,
    img_size: int = 64,
    val_ratio: float = 0.2,
    seed: int = 42,
    data_dir: Optional[str] = None,
) -> Tuple[DataLoader, DataLoader]:
    """
    Trả về train_loader, test_loader cho Animals-10 với chia Stratified 80% Train / 20% Test.
    Sử dụng 2 ImageFolder riêng để tập Train có augmentation còn tập Test chỉ resize + normalize.
    """
    root = find_animals10_dir(data_dir)
    train_base = datasets.ImageFolder(root, transform=get_animals10_transforms(train=True, img_size=img_size))
    eval_base = datasets.ImageFolder(root, transform=get_animals10_transforms(train=False, img_size=img_size))

    targets = np.asarray(train_base.targets)
    rng = np.random.default_rng(seed)
    train_indices: List[int] = []
    val_indices: List[int] = []

    for cls_idx in np.unique(targets):
        cls_pos = np.where(targets == cls_idx)[0]
        rng.shuffle(cls_pos)
        n_val = max(1, int(round(len(cls_pos) * val_ratio)))
        val_indices.extend(cls_pos[:n_val].tolist())
        train_indices.extend(cls_pos[n_val:].tolist())

    rng.shuffle(train_indices)
    val_indices.sort()

    pin_mem = torch.cuda.is_available()
    train_loader = DataLoader(
        Subset(train_base, train_indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        Subset(eval_base, val_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    return train_loader, test_loader


def get_dataloaders(
    batch_size: int = 128,
    num_workers: int = 2,
    dataset: str = "cifar10",
    img_size: Optional[int] = None,
    data_dir: Optional[str] = None,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """
    Trả về train_loader, test_loader cho CIFAR-10 (mặc định) hoặc Animals-10.
    images: (B, 3, H, W), labels: (B,).
    """
    ds = dataset.lower()
    if ds == "animals10":
        size = img_size if img_size is not None else DATASET_DEFAULTS["animals10"][0]
        return get_animals10_dataloaders(
            batch_size=batch_size,
            num_workers=num_workers,
            img_size=size,
            seed=seed,
            data_dir=data_dir,
        )
    if ds != "cifar10":
        raise ValueError(f"dataset không hỗ trợ: '{dataset}'. Chọn 'cifar10' hoặc 'animals10'.")

    pin_mem = torch.cuda.is_available()
    train_set = datasets.CIFAR10(DATA_DIR, train=True, download=True,
                                 transform=get_transforms(train=True))
    test_set = datasets.CIFAR10(DATA_DIR, train=False, download=True,
                                transform=get_transforms(train=False))
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_mem)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_mem)
    return train_loader, test_loader
