import argparse
import random
from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image, ImageEnhance, ImageOps


def random_zoom(image: Image.Image, zoom_range: float = 0.15) -> Image.Image:
    """Randomly zoom in/out by cropping or padding."""
    if zoom_range <= 0:
        return image

    w, h = image.size
    zoom_factor = 1 + random.uniform(-zoom_range, zoom_range)
    new_w, new_h = int(w * zoom_factor), int(h * zoom_factor)

    resized = image.resize((new_w, new_h), Image.BICUBIC)

    if zoom_factor >= 1:
        # crop center
        left = (new_w - w) // 2
        top = (new_h - h) // 2
        return resized.crop((left, top, left + w, top + h))

    canvas = Image.new("RGB", (w, h))
    left = (w - new_w) // 2
    top = (h - new_h) // 2
    canvas.paste(resized, (left, top))
    return canvas


def random_rotate(image: Image.Image, rotation_range: float = 25) -> Image.Image:
    angle = random.uniform(-rotation_range, rotation_range)
    return image.rotate(angle, resample=Image.BICUBIC)


def random_flip(image: Image.Image) -> Image.Image:
    if random.random() < 0.5:
        image = ImageOps.mirror(image)
    if random.random() < 0.15:
        image = ImageOps.flip(image)
    return image


def random_color_jitter(image: Image.Image) -> Image.Image:
    enhancers = [
        ImageEnhance.Brightness,
        ImageEnhance.Contrast,
        ImageEnhance.Color,
    ]
    for enhancer in enhancers:
        factor = random.uniform(0.85, 1.15)
        image = enhancer(image).enhance(factor)
    return image


def random_noise(image: Image.Image, noise_level: float = 0.03) -> Image.Image:
    arr = np.array(image).astype(np.float32)
    noise = np.random.normal(0, 255 * noise_level, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def augment_image(image: Image.Image) -> Image.Image:
    img = image.copy()
    img = random_flip(img)
    img = random_rotate(img)
    img = random_zoom(img)
    img = random_color_jitter(img)
    img = random_noise(img, noise_level=0.015)
    return img


def augment_class(
    class_dir: Path,
    target_count: int,
    image_format: str = "jpg",
) -> int:
    existing_images = sorted(class_dir.glob(f"*.{image_format}"))

    if not existing_images:
        raise ValueError(f"No base images found in {class_dir}")

    current_count = len(existing_images)
    if current_count >= target_count:
        return 0

    created = 0
    while current_count + created < target_count:
        source_path = random.choice(existing_images)
        base_image = Image.open(source_path).convert("RGB")
        augmented = augment_image(base_image)

        new_name = f"{source_path.stem}_aug_{current_count + created + 1:04d}.{image_format}"
        save_path = class_dir / new_name
        augmented.save(save_path, quality=95)
        created += 1

    return created


def ensure_dataset(
    base_dir: Path,
    target_counts: Dict[str, int],
    image_format: str = "jpg",
) -> None:
    for class_name, target in target_counts.items():
        class_dir = base_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        created = augment_class(class_dir, target, image_format=image_format)
        print(f"{class_name}: added {created} images (target {target})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline augmentation to reach target dataset sizes.")
    parser.add_argument(
        "--base-dir",
        default="PCOS",
        help="Root directory containing class subdirectories.",
    )
    parser.add_argument(
        "--target-pcos",
        type=int,
        default=200,
        help="Target number of images for the PCOS/infected class.",
    )
    parser.add_argument(
        "--target-nonpcos",
        type=int,
        default=200,
        help="Target number of images for the non-PCOS class.",
    )
    parser.add_argument(
        "--infected-name",
        default="infected",
        help="Folder name for PCOS-positive images.",
    )
    parser.add_argument(
        "--noninfected-name",
        default="noninfected",
        help="Folder name for PCOS-negative images.",
    )
    parser.add_argument(
        "--image-format",
        default="jpg",
        help="Image file extension to read/write.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_dir)

    target_counts = {
        args.infected_name: args.target_pcos,
        args.noninfected_name: args.target_nonpcos,
    }

    ensure_dataset(base_dir, target_counts, image_format=args.image_format)


if __name__ == "__main__":
    main()

