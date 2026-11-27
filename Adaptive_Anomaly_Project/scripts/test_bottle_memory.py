"""
Stage 2A Test Script: Test Bottle Memory Bank Retrieval
- Loads the Bottle normal memory bank and FAISS index
- Tests multiple normal bottle images
- Tests multiple defective bottle images
- Runs Grounding DINO to obtain bottle bounding box
- Crops the localized bottle region
- Extracts DINOv2 L2-normalized feature embedding
- Queries FAISS memory bank for top-k nearest normal similarities
- Saves visual debugging crops (original + bounding box and cropped bottle)
"""

import os
import sys
import glob
import json
import argparse
import logging
from typing import Dict, Any, List, Tuple
import yaml
import numpy as np
from PIL import Image

# Ensure project and backend directories are in python path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(current_dir)
backend_dir = os.path.join(project_dir, "backend")

for path in [project_dir, backend_dir]:
    if path not in sys.path:
        sys.path.insert(0, path)

# pyrefly: ignore [missing-import]
from models.grounding_dino import GroundingDINODetector
from src.features.dinov2_extractor import DINOv2Extractor
from src.memory.faiss_memory import FAISSMemory
from src.utils.crop_utils import get_padded_box, crop_region, save_crop_and_box_visualization

# Configure logging
logging.basicConfig(level=logging.INFO, format="[INFO] %(message)s")
logger = logging.getLogger("TestBottleMemory")


def load_config(config_path: str) -> Dict[str, Any]:
    """Loads YAML configuration file."""
    if not os.path.isabs(config_path):
        candidate1 = os.path.join(project_dir, config_path)
        candidate2 = os.path.abspath(config_path)
        if os.path.exists(candidate1):
            config_path = candidate1
        elif os.path.exists(candidate2):
            config_path = candidate2
        else:
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def resolve_path(base_dir: str, rel_path: str) -> str:
    """Resolves a path relative to project root if not absolute."""
    if os.path.isabs(rel_path):
        return rel_path
    return os.path.normpath(os.path.join(base_dir, rel_path))


def run_memory_test(config_path: str = "configs/bottle_stage2.yaml"):
    config = load_config(config_path)

    product = config.get("product", "bottle")
    prompt = config.get("prompt", "bottle.")
    dinov2_model_name = config.get("dinov2_model", "facebook/dinov2-base")
    device_setting = config.get("device", "auto")
    top_k = int(config.get("memory_top_k", 5))
    box_threshold = float(config.get("box_threshold", 0.20))
    text_threshold = float(config.get("text_threshold", 0.15))
    padding_ratio = float(config.get("crop_padding_ratio", 0.02))
    save_debug_crops = bool(config.get("save_debug_crops", True))

    memory_bank_dir = resolve_path(project_dir, config.get("memory_bank_dir", "models/bottle/memory_bank"))
    visualizations_dir = resolve_path(project_dir, config.get("visualizations_dir", "outputs/stage2/visualizations"))
    test_samples_dir = resolve_path(project_dir, config.get("test_samples_dir", "data/samples"))
    train_good_dir = resolve_path(project_dir, config.get("train_good_dir", "data/train_good/bottle/train/good"))

    index_path = os.path.join(memory_bank_dir, "bottle_normal.index")
    metadata_path = os.path.join(memory_bank_dir, "bottle_metadata.json")
    features_path = os.path.join(memory_bank_dir, "bottle_normal_features.npy")

    if not os.path.exists(index_path) or not os.path.exists(metadata_path):
        raise FileNotFoundError(
            f"Memory bank artifacts missing in {memory_bank_dir}. Please run build_bottle_memory.py first."
        )

    # 1. Load FAISS Memory Bank
    faiss_mem = FAISSMemory()
    faiss_mem.load_index(index_path, metadata_path=metadata_path)
    logger.info(f"Loaded memory bank with {faiss_mem.index.ntotal} normal prototypes.")

    # 2. Initialize Models
    grounding = GroundingDINODetector(box_threshold=box_threshold, text_threshold=text_threshold)
    extractor = DINOv2Extractor(model_name=dinov2_model_name, device=device_setting, normalize=True)

    # 3. Select Test Images (Normal & Defective)
    normal_candidates = [
        os.path.join(test_samples_dir, "good_bottle.png"),
        os.path.join(train_good_dir, "000.png"),
        os.path.join(train_good_dir, "001.png"),
        os.path.join(project_dir, "bottle", "test", "good", "000.png"),
    ]
    normal_test_images = [p for p in normal_candidates if os.path.exists(p)]

    defective_candidates = [
        os.path.join(test_samples_dir, "broken_small_bottle.png"),
        os.path.join(test_samples_dir, "broken_large_bottle.png"),
        os.path.join(test_samples_dir, "contamination_bottle.png"),
        os.path.join(project_dir, "bottle", "test", "broken_large", "000.png"),
        os.path.join(project_dir, "bottle", "test", "broken_small", "000.png"),
        os.path.join(project_dir, "bottle", "test", "contamination", "000.png"),
    ]
    defective_test_images = [p for p in defective_candidates if os.path.exists(p)]

    print("\n==================================================")
    print("BOTTLE MEMORY TEST")
    print("==================================================")

    def evaluate_sample(image_path: str, category_label: str):
        img_name = os.path.basename(image_path)
        pil_img = Image.open(image_path).convert("RGB")
        img_w, img_h = pil_img.size

        # Run Grounding DINO
        detection = grounding.detect(
            image=pil_img,
            prompts=prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            is_product_query=True
        )

        best_box = detection.get("best_box")
        confidence = float(detection.get("best_score", 0.0))

        if best_box is None:
            raw_box = [int(img_w * 0.05), int(img_h * 0.05), int(img_w * 0.95), int(img_h * 0.95)]
            confidence = 0.50
        else:
            raw_box = best_box

        padded_box = get_padded_box(raw_box, (img_w, img_h), padding_ratio=padding_ratio)
        crop_img = crop_region(pil_img, padded_box)

        # Save visual debugging
        if save_debug_crops:
            stem = os.path.splitext(img_name)[0]
            save_crop_and_box_visualization(
                image=pil_img,
                box=padded_box,
                confidence=confidence,
                label=f"{category_label}_{product}",
                output_prefix=f"{category_label}_{stem}",
                output_dir=visualizations_dir
            )

        # Extract DINOv2 feature
        feat = extractor.extract_feature_from_crop(crop_img)

        # Query FAISS memory bank
        similarities, indices, matched_metadata = faiss_mem.search(feat, k=top_k)

        print(f"\nImage: {img_name} ({category_label})")
        print(f"Grounding confidence: {confidence:.2f}")
        print("Nearest normal similarities:")
        for sim in similarities:
            print(f"{sim:.2f}")

        return {
            "image": img_name,
            "category": category_label,
            "confidence": confidence,
            "similarities": [float(s) for s in similarities],
            "indices": [int(i) for i in indices]
        }

    results = []

    # Run for Normal Samples
    for p in normal_test_images[:2]:
        results.append(evaluate_sample(p, "normal"))

    # Run for Defective Samples
    for p in defective_test_images[:3]:
        results.append(evaluate_sample(p, "defective"))

    print("\n==================================================")
    print("RESEARCH CONSTRAINT NOTICE:")
    print("Do NOT claim that these numbers prove anomaly detection.")
    print("At this stage we are only validating feature-space similarity.")
    print("==================================================\n")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Normal Bottle Memory Bank")
    parser.add_argument("--config", default="configs/bottle_stage2.yaml", help="Path to config YAML")
    args = parser.parse_args()

    run_memory_test(args.config)
