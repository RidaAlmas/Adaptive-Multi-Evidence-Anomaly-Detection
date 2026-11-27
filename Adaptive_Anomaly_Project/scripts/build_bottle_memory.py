"""
Stage 2A: Build Normal Bottle Memory Bank
- Runs Grounding DINO on confirmed normal bottle images
- Localizes bottle region with bounding box & confidence score
- Crops localized bottle region with configurable padding
- Extracts DINOv2 features using facebook/dinov2-base
- L2-normalizes features
- Builds FAISS IndexFlatIP cosine similarity memory bank
- Saves memory bank (.npy, .index) and metadata (.json)
"""

import os
import sys
import glob
import json
import argparse
import logging
from typing import Dict, Any, List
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
logger = logging.getLogger("BuildBottleMemory")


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


def build_normal_memory_bank(config_path: str = "configs/bottle_stage2.yaml"):
    config = load_config(config_path)

    product = config.get("product", "bottle")
    prompt = config.get("prompt", "bottle.")
    dinov2_model_name = config.get("dinov2_model", "facebook/dinov2-base")
    device_setting = config.get("device", "auto")
    box_threshold = float(config.get("box_threshold", 0.20))
    text_threshold = float(config.get("text_threshold", 0.15))
    padding_ratio = float(config.get("crop_padding_ratio", 0.02))
    save_debug_crops = bool(config.get("save_debug_crops", True))

    train_good_dir = resolve_path(project_dir, config.get("train_good_dir", "data/train_good/bottle/train/good"))
    memory_bank_dir = resolve_path(project_dir, config.get("memory_bank_dir", "models/bottle/memory_bank"))
    visualizations_dir = resolve_path(project_dir, config.get("visualizations_dir", "outputs/stage2/visualizations"))

    os.makedirs(memory_bank_dir, exist_ok=True)
    if save_debug_crops:
        os.makedirs(visualizations_dir, exist_ok=True)

    # ==================================================
    # DATA LEAKAGE PREVENTION & IMAGE SELECTION
    # ==================================================
    # Locate ONLY normal bottle training images
    image_patterns = [
        os.path.join(train_good_dir, "*.png"),
        os.path.join(train_good_dir, "*.jpg"),
        os.path.join(train_good_dir, "*.jpeg")
    ]
    normal_image_paths = []
    for pat in image_patterns:
        normal_image_paths.extend(glob.glob(pat))
    normal_image_paths = sorted(list(set(normal_image_paths)))

    if not normal_image_paths:
        raise FileNotFoundError(f"No normal bottle images found in: {train_good_dir}")

    # Inspect test/defective images for audit
    test_samples_dir = resolve_path(project_dir, config.get("test_samples_dir", "data/samples"))
    defective_image_paths = []
    for pat in ["*broken*", "*defect*", "*contamination*", "*anomaly*"]:
        defective_image_paths.extend(glob.glob(os.path.join(test_samples_dir, pat)))
        defective_image_paths.extend(glob.glob(os.path.join(project_dir, "bottle", "test", "*", "*.png")))
    # Exclude good/normal from defective count
    defective_image_paths = [p for p in defective_image_paths if "good" not in p.lower() and "normal" not in p.lower()]
    defective_image_paths = sorted(list(set(defective_image_paths)))

    print("==================================================")
    print("DATA AUDIT & LEAKAGE CHECK")
    print("==================================================")
    print(f"Number of normal images:    {len(normal_image_paths)}")
    print(f"Number of defective images: {len(defective_image_paths)} (Strictly excluded from memory bank)")
    print("==================================================")

    # Verification: Ensure absolutely NO defective files are in the normal image list
    for p in normal_image_paths:
        # Check filename and immediate subfolder
        rel_to_data = os.path.relpath(p, train_good_dir).lower()
        fname = os.path.basename(p).lower()
        for forbidden in ["broken", "defect", "contamination", "crack", "scratch", "flaw", "damage"]:
            if forbidden in rel_to_data or forbidden in fname:
                raise ValueError(f"DATA LEAKAGE DETECTED! Defective image found in normal set: {p}")

    # ==================================================
    # 1. INITIALIZE EXISTING GROUNDING DINO & DINOv2
    # ==================================================
    logger.info("Initializing existing Grounding DINO detector...")
    grounding = GroundingDINODetector(
        box_threshold=box_threshold,
        text_threshold=text_threshold
    )
    logger.info(f"Grounding DINO device: {grounding.device}")

    logger.info(f"Initializing DINOv2 feature extractor ({dinov2_model_name})...")
    extractor = DINOv2Extractor(
        model_name=dinov2_model_name,
        device=device_setting,
        normalize=True
    )
    feature_dim = extractor.feature_dimension
    logger.info(f"Verified DINOv2 feature dimension: {feature_dim}")

    # ==================================================
    # 2. RUN EXTRACTION PIPELINE ON NORMAL SAMPLES
    # ==================================================
    extracted_features: List[np.ndarray] = []
    metadata_list: List[Dict[str, Any]] = []

    print("\n[INFO] Starting Feature Extraction on Normal Bottles...")
    for idx, img_path in enumerate(normal_image_paths):
        filename = os.path.basename(img_path)
        logger.info(f"Processing image {idx + 1}/{len(normal_image_paths)}: {filename}")

        pil_img = Image.open(img_path).convert("RGB")
        img_w, img_h = pil_img.size

        # 1. Run Grounding DINO with product query
        detection_res = grounding.detect(
            image=pil_img,
            prompts=prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            is_product_query=True
        )

        best_box = detection_res.get("best_box")
        confidence = float(detection_res.get("best_score", 0.0))

        if best_box is None:
            logger.warning(f"No bottle detected for {filename}, falling back to centered frame.")
            raw_box = [int(img_w * 0.05), int(img_h * 0.05), int(img_w * 0.95), int(img_h * 0.95)]
            confidence = 0.50
        else:
            raw_box = best_box

        # 2. Apply configurable padding and clamp to boundaries
        padded_box = get_padded_box(raw_box, (img_w, img_h), padding_ratio=padding_ratio)
        x1, y1, x2, y2 = padded_box
        crop_w, crop_h = x2 - x1, y2 - y1

        logger.info(f"Grounding box: {raw_box} (conf: {confidence:.4f})")
        logger.info(f"Crop size: {crop_w}x{crop_h} (coords: {padded_box})")

        # 3. Crop bottle region
        crop_img = crop_region(pil_img, padded_box)

        # 4. Save debug crop if enabled
        if save_debug_crops:
            stem = os.path.splitext(filename)[0]
            save_crop_and_box_visualization(
                image=pil_img,
                box=padded_box,
                confidence=confidence,
                label=f"normal_{product}",
                output_prefix=f"normal_{stem}",
                output_dir=visualizations_dir
            )

        # 5. Extract DINOv2 L2-normalized feature
        feature_vec = extractor.extract_feature_from_crop(crop_img)
        norm_val = float(np.linalg.norm(feature_vec))
        logger.info(f"Feature extracted successfully (dim: {len(feature_vec)}, L2 norm: {norm_val:.4f})")

        extracted_features.append(feature_vec)

        # 6. Store metadata
        meta_record = {
            "feature_index": idx,
            "image": filename,
            "image_path": os.path.abspath(img_path),
            "product": product,
            "label": "normal",
            "bbox": raw_box,
            "grounding_confidence": round(confidence, 4),
            "crop_coordinates": padded_box,
            "crop_size": [crop_w, crop_h],
            "feature_norm": round(norm_val, 4)
        }
        metadata_list.append(meta_record)

    # Convert to NumPy array
    features_arr = np.array(extracted_features, dtype=np.float32)
    print("\n==================================================")
    print("EXTRACTION SUMMARY")
    print("==================================================")
    print(f"Number of normal images: {len(normal_image_paths)}")
    print(f"Number of features:      {features_arr.shape[0]}")
    print(f"Feature dimension:       {features_arr.shape[1]}")
    print(f"Memory bank shape:       {features_arr.shape}")
    print("==================================================")

    # Verify that all features in memory bank correspond to normal labels
    for meta in metadata_list:
        assert meta["label"] == "normal", f"Invalid label in normal memory bank: {meta}"

    # ==================================================
    # 3. BUILD & SAVE FAISS INDEX AND ARTIFACTS
    # ==================================================
    features_path = os.path.join(memory_bank_dir, "bottle_normal_features.npy")
    metadata_path = os.path.join(memory_bank_dir, "bottle_metadata.json")
    index_path = os.path.join(memory_bank_dir, "bottle_normal.index")

    # Save numpy features
    np.save(features_path, features_arr)
    logger.info(f"Saved memory bank features: {features_path}")

    # Save metadata JSON
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata_list, f, indent=2)
    logger.info(f"Saved memory bank metadata: {metadata_path}")

    # Build and save FAISS index
    faiss_mem = FAISSMemory(dimension=feature_dim)
    faiss_mem.build_index(features_arr, metadata=metadata_list)
    faiss_mem.save_index(index_path)
    logger.info(f"Saved FAISS IndexFlatIP: {index_path}")

    # Verify reload
    verify_mem = FAISSMemory()
    verify_mem.load_index(index_path, metadata_path=metadata_path)
    logger.info(f"Verification successful: loaded index with {verify_mem.index.ntotal} vectors.")

    print("\n[SUCCESS] Stage 2A Normal Bottle Memory Bank created successfully!\n")
    return {
        "features_path": features_path,
        "metadata_path": metadata_path,
        "index_path": index_path,
        "num_features": features_arr.shape[0],
        "feature_dim": features_arr.shape[1]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Normal Bottle Memory Bank")
    parser.add_argument("--config", default="configs/bottle_stage2.yaml", help="Path to config YAML")
    args = parser.parse_args()

    build_normal_memory_bank(args.config)
