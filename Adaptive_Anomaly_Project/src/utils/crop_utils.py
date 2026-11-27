"""
Bounding Box and Crop Utilities for Stage 2A
Handles padding, coordinate clamping, cropping, and visual debugging.
"""

import os
from typing import Tuple, List, Optional, Union
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2


def get_padded_box(
    box: List[Union[int, float]],
    image_size: Tuple[int, int],
    padding_ratio: float = 0.02
) -> List[int]:
    """
    Applies small padding around the bounding box and clamps to image boundaries.
    
    Args:
        box: [x1, y1, x2, y2]
        image_size: (width, height)
        padding_ratio: Fractional padding relative to box dimensions.
        
    Returns:
        [x1, y1, x2, y2] as clamped integers.
    """
    img_w, img_h = image_size
    x1, y1, x2, y2 = [float(c) for c in box]

    bw = x2 - x1
    bh = y2 - y1

    pad_x = bw * padding_ratio
    pad_y = bh * padding_ratio

    px1 = int(max(0, np.floor(x1 - pad_x)))
    py1 = int(max(0, np.floor(y1 - pad_y)))
    px2 = int(min(img_w, np.ceil(x2 + pad_x)))
    py2 = int(min(img_h, np.ceil(y2 + pad_y)))

    # Ensure box has non-zero positive area
    if px2 <= px1:
        px2 = min(img_w, px1 + 10)
    if py2 <= py1:
        py2 = min(img_h, py1 + 10)

    return [px1, py1, px2, py2]


def crop_region(
    image: Image.Image,
    box: List[int]
) -> Image.Image:
    """
    Crops the specified region from a PIL Image.
    """
    return image.crop((box[0], box[1], box[2], box[3]))


def save_crop_and_box_visualization(
    image: Image.Image,
    box: List[int],
    confidence: float,
    label: str,
    output_prefix: str,
    output_dir: str
) -> Tuple[str, str]:
    """
    Saves:
      1. Original image with Grounding DINO bounding box overlay.
      2. Cropped bottle image.
      
    Returns:
      (box_image_path, crop_image_path)
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. Annotated Box Image
    vis_img = image.copy()
    draw = ImageDraw.Draw(vis_img)
    x1, y1, x2, y2 = box

    # Draw bounding box
    outline_color = (0, 255, 0) if "normal" in label.lower() or "bottle" in label.lower() else (255, 0, 0)
    for offset in range(3):
        draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset], outline=outline_color)

    # Text banner
    text = f"{label} ({confidence:.2f})"
    draw.rectangle([x1, max(0, y1 - 20), x1 + len(text) * 9, max(20, y1)], fill=outline_color)
    draw.text((x1 + 3, max(0, y1 - 18)), text, fill=(0, 0, 0))

    box_path = os.path.join(output_dir, f"{output_prefix}_box.jpg")
    vis_img.save(box_path, quality=95)

    # 2. Crop Image
    cropped = crop_region(image, box)
    crop_path = os.path.join(output_dir, f"{output_prefix}_crop.jpg")
    cropped.save(crop_path, quality=95)

    return box_path, crop_path
