"""
Stage 2: Build Normal Product Memory Bank
Discovers normal bottle training images, extracts L2-normalized DINOv2 embeddings,
and creates persistent memory bank artifacts in data/memory_bank/
"""

import os
import sys
import glob
import json
import argparse
import numpy as np
from PIL import Image
import torch

# Ensure project and backend directories are in Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(current_dir) if os.path.basename(current_dir) == "scripts" else current_dir
backend_dir = os.path.join(project_dir, "backend")

for p in [project_dir, backend_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.features.dinov2_extractor import DINOv2Extractor
from src.memory.faiss_memory import FAISSMemory


def build_memory_bank(
    data_dir: str = None,
    output_dir: str = None,
    model_name: str = "facebook/dinov2-base",
    device: str = "auto"
):
    if data_dir is None:
        data_dir = os.path.join(project_dir, "data", "train_good", "bottle", "train", "good")
        if not os.path.exists(data_dir):
            data_dir = os.path.join(project_dir, "data", "train_good")

    if output_dir is None:
        output_dir = os.path.join(project_dir, "data", "memory_bank")

    os.makedirs(output_dir, exist_ok=True)

    # 1. Discover normal images
    patterns = [
        os.path.join(data_dir, "*.png"),
        os.path.join(data_dir, "*.jpg"),
        os.path.join(data_dir, "*.jpeg")
    ]
    image_paths = []
    for pat in patterns:
        image_paths.extend(glob.glob(pat))
    image_paths = sorted(list(set(image_paths)))

    # Ensure no defect samples are in normal training images
    image_paths = [
        p for p in image_paths
        if not any(f in os.path.basename(p).lower() for f in ["broken", "defect", "contamination", "crack", "scratch"])
    ]

    if not image_paths:
        raise FileNotFoundError(f"No normal bottle images found in: {data_dir}")

    # 2. Initialize DINOv2 feature extractor
    extractor = DINOv2Extractor(model_name=model_name, device=device, normalize=True)
    feat_dim = extractor.feature_dimension

    # 3. Extract features
    features_list = []
    metadata_list = []

    for idx, img_path in enumerate(image_paths):
        fname = os.path.basename(img_path)
        img = Image.open(img_path).convert("RGB")
        feat = extractor.extract_feature(img)
        features_list.append(feat)

        metadata_list.append({
            "index": idx,
            "filename": fname,
            "path": os.path.abspath(img_path),
            "product": "bottle",
            "category": "normal",
            "feature_dim": feat_dim
        })

    features_arr = np.array(features_list, dtype=np.float32)

    # 4. Save artifacts
    features_file = os.path.join(output_dir, "normal_features.npy")
    metadata_file = os.path.join(output_dir, "metadata.json")
    index_file = os.path.join(output_dir, "normal_index.faiss")

    np.save(features_file, features_arr)

    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata_list, f, indent=2)

    # Build and save FAISS index
    faiss_mem = FAISSMemory(dimension=feat_dim)
    faiss_mem.build_index(features_arr, metadata=metadata_list)
    faiss_mem.save_index(index_file)

    # Also mirror into models/bottle/memory_bank for backward compatibility
    compat_dir = os.path.join(project_dir, "models", "bottle", "memory_bank")
    os.makedirs(compat_dir, exist_ok=True)
    np.save(os.path.join(compat_dir, "bottle_normal_features.npy"), features_arr)
    with open(os.path.join(compat_dir, "bottle_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata_list, f, indent=2)
    faiss_mem.save_index(os.path.join(compat_dir, "bottle_normal.index"))

    # Print requested output
    rel_feat = os.path.relpath(features_file, project_dir).replace("\\", "/")
    rel_meta = os.path.relpath(metadata_file, project_dir).replace("\\", "/")
    rel_idx = os.path.relpath(index_file, project_dir).replace("\\", "/")

    print("NORMAL MEMORY BANK")
    print("------------------")
    print(f"Images: {len(image_paths)}")
    print(f"Feature dimension: {feat_dim}")
    print(f"Saved: {rel_feat}")
    print(f"Saved: {rel_meta}")
    print(f"Saved: {rel_idx}")

    return {
        "num_images": len(image_paths),
        "feature_dim": feat_dim,
        "features_file": features_file,
        "metadata_file": metadata_file,
        "index_file": index_file
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Normal Product Memory Bank")
    parser.add_argument("--data-dir", default=None, help="Directory containing normal images")
    parser.add_argument("--output-dir", default=None, help="Output directory for memory bank")
    parser.add_argument("--model", default="facebook/dinov2-base", help="DINOv2 model name")
    parser.add_argument("--device", default="auto", help="Device (auto/cpu/cuda)")
    args = parser.parse_args()

    build_memory_bank(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model,
        device=args.device
    )
