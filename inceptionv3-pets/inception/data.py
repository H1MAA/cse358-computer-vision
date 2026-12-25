"""Dataset loading for the Pets Facial Expression dataset (ImageFolder layout).

Expected layout, as in the Kaggle download ("Master Folder"):

    <data_dir>/train/<class>/*.jpg
    <data_dir>/valid/<class>/*.jpg
    <data_dir>/test/<class>/*.jpg
"""
import os
import shutil

from PIL import Image
from torchvision import transforms
from torchvision.datasets import ImageFolder

IMG_SIZE = 299  # Inception-v3 input size


def eval_transform(img_size=IMG_SIZE):
    """Resize and convert to a [0, 1] tensor. The model normalises internally."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])


def load_split(data_dir, split, img_size=IMG_SIZE):
    """ImageFolder for one split ("train", "valid" or "test")."""
    return ImageFolder(os.path.join(data_dir, split), transform=eval_transform(img_size))


def materialise_augmentations(src_dir, dst_dir, copies_per_image=3, seed=0):
    """Write each training image plus `copies_per_image` augmented copies to dst_dir.

    This is how the 2025 run augmented the data: the copies are made once,
    before training, so every epoch sees the same fixed variants (see the
    README's known limitations). The augmentation recipe was written by
    Ahmed Reda for the original course repo.
    """
    import torch

    torch.manual_seed(seed)
    augmentation = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.RandomGrayscale(p=0.1),
    ])
    for class_name in sorted(os.listdir(src_dir)):
        src_class = os.path.join(src_dir, class_name)
        if not os.path.isdir(src_class):
            continue
        dst_class = os.path.join(dst_dir, class_name)
        os.makedirs(dst_class, exist_ok=True)
        for img_name in sorted(os.listdir(src_class)):
            img_path = os.path.join(src_class, img_name)
            shutil.copy2(img_path, os.path.join(dst_class, f"orig_{img_name}"))
            image = Image.open(img_path).convert("RGB")
            for i in range(copies_per_image):
                augmentation(image).save(os.path.join(dst_class, f"aug_{i}_{img_name}"))
    return dst_dir
