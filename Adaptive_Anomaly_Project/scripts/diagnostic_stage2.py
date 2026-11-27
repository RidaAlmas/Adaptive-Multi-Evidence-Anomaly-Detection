"""
Stage 2 Detailed Diagnostic Script
Prints in-depth inspection metrics for Stage 2 Multi-Modal Normality Verification
"""

import os
import sys
import json
import numpy as np
from PIL import Image
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(current_dir) if os.path.basename(current_dir) == "scripts" else current_dir
backend_dir = os.path.join(project_dir, "backend")

for p in [project_dir, backend_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

# pyrefly: ignore [missing-import]
from models.grounding_dino import GroundingDINODetector
from src.verification.normality_verifier import NormalityVerifier

def run_diagnostic():
    samples_dir = os.path.join(project_dir, "data", "samples")
    test_images = [
        "good_bottle.png",
        "broken_small_bottle.png",
        "broken_large_bottle.png"
    ]

    detector = GroundingDINODetector()
    verifier = NormalityVerifier()

    diagnostic_prompts = [
        "surface defect",
        "damaged area",
        "abnormal region",
        "crack",
        "scratch",
        "broken area",
        "contamination"
    ]

    print("=" * 70)
    print("STAGE 2 IN-DEPTH DIAGNOSTIC RUN")
    print("=" * 70)

    for img_name in test_images:
        img_path = os.path.join(samples_dir, img_name)
        if not os.path.exists(img_path):
            img_path = os.path.join(samples_dir, "bottle", img_name)
        
        pil_img = Image.open(img_path).convert("RGB")
        w, h = pil_img.size

        # 1. Grounding DINO detection
        best_box = None
        best_score = 0.0
        best_label = "None"

        for pmt in diagnostic_prompts:
            res = detector.detect(
                image=pil_img,
                prompts=pmt,
                box_threshold=0.25,
                text_threshold=0.15,
                is_product_query=False
            )
            box = res.get("best_box")
            sc = float(res.get("best_score", 0.0))
            if box and sc > best_score:
                best_box = box
                best_score = sc
                best_label = res.get("best_label", pmt)

        # 2. Extract Candidate Crop & Features
        if best_box is not None:
            x1, y1, x2, y2 = [int(round(c)) for c in best_box]
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(x1 + 4, min(w, x2))
            y2 = max(y1 + 4, min(h, y2))
            crop_pil = pil_img.crop((x1, y1, x2, y2))
            crop_dims = (x2 - x1, y2 - y1)
            crop_ratio = ((x2 - x1) * (y2 - y1)) / float(w * h)
        else:
            crop_dims = (0, 0)
            crop_ratio = 0.0
            crop_pil = pil_img

        feat_768 = verifier.extractor.extract_feature_from_crop(crop_pil)

        # 3. FAISS Memory Bank Query
        sims, indices, metas = verifier.faiss_mem.search(feat_768, k=5)
        nearest_sim = float(sims[0]) if len(sims) > 0 else 0.0
        # Cosine distance = 1 - cosine similarity (since vectors are L2-normalized)
        nearest_dist = 1.0 - nearest_sim

        # 4. Normalising Flow PCA & NLL
        feat_pca = verifier.pca_model.transform(feat_768.reshape(1, -1))
        norm_pca = feat_pca / np.linalg.norm(feat_pca, axis=-1, keepdims=True)
        feat_9 = norm_pca[0]

        feat_t = torch.tensor(norm_pca, dtype=torch.float32, device=verifier.device)
        with torch.no_grad():
            nll = float(verifier.flow_model.compute_nll(feat_t).cpu().item())
            log_likelihood = -nll

        # 5. Flow anomaly score calculation
        mu = verifier.flow_stats.get("nll_mean", 0.0)
        p95 = verifier.flow_stats.get("nll_p95", 10.0)
        scale = max(1e-4, p95 - mu)
        if nll <= mu:
            flow_anomaly_score = 0.20 * max(0.05, 1.0 + (nll - mu) / (2.0 * scale))
        else:
            flow_anomaly_score = 0.20 + 0.75 * min(1.0, (nll - mu) / scale)
        flow_anomaly_score = float(np.clip(flow_anomaly_score, 0.01, 0.99))

        # 6. Fusion terms
        w1, w2, w3 = verifier.weights
        contrib_grounding = w1 * float(np.clip(best_score, 0.0, 1.0))
        memory_anomaly = float(np.clip(1.0 - nearest_sim, 0.0, 1.0))
        contrib_memory = w2 * memory_anomaly
        contrib_flow = w3 * float(np.clip(flow_anomaly_score, 0.0, 1.0))
        combined_score = contrib_grounding + contrib_memory + contrib_flow
        decision = "ANOMALY" if combined_score >= verifier.decision_threshold else "NORMAL"

        # Diagnostic Print
        print(f"\n--- IMAGE: {img_name} ---")
        print(f"Crop Bounding Box: {best_box}")
        print(f"Crop Dimensions: {crop_dims} ({crop_ratio*100:.1f}% of full {w}x{h} image)")
        print(f"Candidate Prompt: '{best_label}'")
        print(f"Grounding Score: {best_score:.4f}")
        print()
        print("FAISS Memory Bank:")
        print(f"  Nearest-neighbor Cosine Distance: {nearest_dist:.4f}")
        print(f"  Nearest-neighbor Cosine Similarity: {nearest_sim:.4f}")
        print(f"  Top-5 Similarities: {[round(float(s), 4) for s in sims]}")
        print()
        print("Normalising Flow (9 PCA features):")
        print(f"  Input Features (dim 9): {np.array2string(feat_9, precision=4, suppress_small=True)}")
        print(f"  Input Feature Min: {feat_9.min():.4f}, Max: {feat_9.max():.4f}, Norm: {np.linalg.norm(feat_9):.4f}")
        print(f"  Raw Flow NLL: {nll:.4f}")
        print(f"  Raw Flow Log Likelihood: {log_likelihood:.4f}")
        print(f"  Training stats: mu={mu:.4f}, p95={p95:.4f}, scale={scale:.4f}")
        print(f"  Normalized Flow Anomaly Score: {flow_anomaly_score:.4f}")
        print()
        print("Fusion Breakdown:")
        print(f"  Grounding contribution [w1={w1:.2f} * {best_score:.4f}]:     +{contrib_grounding:.4f}")
        print(f"  Memory anomaly contribution [w2={w2:.2f} * {memory_anomaly:.4f}]:   +{contrib_memory:.4f} (where 1 - S_mem = {1.0 - nearest_sim:.4f})")
        print(f"  Flow anomaly contribution [w3={w3:.2f} * {flow_anomaly_score:.4f}]:     +{contrib_flow:.4f}")
        print(f"  -------------------------------------------------------------")
        print(f"  Final Combined Score: {combined_score:.4f}")
        print(f"  Decision Threshold:   {verifier.decision_threshold:.4f}")
        print(f"  Final Decision:       {decision}")

if __name__ == "__main__":
    run_diagnostic()
