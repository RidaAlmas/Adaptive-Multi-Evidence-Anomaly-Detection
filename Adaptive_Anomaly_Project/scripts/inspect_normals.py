"""
Diagnostic script to evaluate NORMAL reference images through Stage 2
"""
import os
import sys
import glob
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

def inspect_normals():
    train_dir = os.path.join(project_dir, "data", "train_good", "bottle", "train", "good")
    normal_files = sorted(glob.glob(os.path.join(train_dir, "*.png")))
    
    detector = GroundingDINODetector()
    verifier = NormalityVerifier()
    
    diagnostic_prompts = [
        "surface defect", "damaged area", "abnormal region", 
        "crack", "scratch", "broken area", "contamination"
    ]
    
    print(f"Evaluating {len(normal_files)} NORMAL reference images...")
    normal_results = []
    
    for f in normal_files:
        img_name = os.path.basename(f)
        img = Image.open(f).convert("RGB")
        w, h = img.size
        
        # 1. Grounding DINO candidate search
        best_box = None
        best_score = 0.0
        best_label = "None"
        for pmt in diagnostic_prompts:
            res = detector.detect(img, prompts=pmt, box_threshold=0.25, text_threshold=0.15, is_product_query=False)
            b = res.get("best_box")
            sc = float(res.get("best_score", 0.0))
            if b and sc > best_score:
                best_score = sc
                best_box = b
                best_label = res.get("best_label", pmt)
                
        # 2. Extract crop & features
        if best_box:
            x1, y1, x2, y2 = [int(round(c)) for c in best_box]
            crop = img.crop((x1, y1, x2, y2))
            crop_size = (x2 - x1, y2 - y1)
            feat = verifier.extractor.extract_feature_from_crop(crop)
        else:
            crop_size = (w, h)
            feat = verifier.extractor.extract_feature(img)
            
        # 3. FAISS similarity
        sims, idxs, metas = verifier.faiss_mem.search(feat, k=5)
        nearest_sim = float(sims[0]) if len(sims) > 0 else 0.0
        nearest_meta = metas[0] if metas and len(metas) > 0 else {}
        nearest_img = nearest_meta.get("filename", "unknown") if isinstance(nearest_meta, dict) else "unknown"
        
        # 4. Flow NLL
        feat_pca = verifier.pca_model.transform(feat.reshape(1, -1))
        norm_pca = feat_pca / np.linalg.norm(feat_pca, axis=-1, keepdims=True)
        feat_t = torch.tensor(norm_pca, dtype=torch.float32, device=verifier.device)
        with torch.no_grad():
            nll = float(verifier.flow_model.compute_nll(feat_t).cpu().item())
            
        normal_results.append({
            "name": img_name,
            "detected": best_box is not None,
            "box": best_box,
            "crop_size": crop_size,
            "prompt": best_label,
            "gnd_score": best_score,
            "nearest_img": nearest_img,
            "sim": nearest_sim,
            "nll": nll
        })
        print(f"{img_name:10s} | Det: {str(best_box is not None):5s} | Gnd: {best_score:.4f} ({best_label[:12]}) | Crop: {crop_size} | Sim: {nearest_sim:.4f} (near {nearest_img}) | NLL: {nll:.4f}")

    sims = [r["sim"] for r in normal_results]
    nlls = [r["nll"] for r in normal_results]
    gnds = [r["gnd_score"] for r in normal_results]
    
    print("\n--- NORMAL REFERENCE STATISTICS ---")
    print(f"Similarity: Mean={np.mean(sims):.4f}, Std={np.std(sims):.4f}, Min={np.min(sims):.4f}, Max={np.max(sims):.4f}, P5={np.percentile(sims, 5):.4f}")
    print(f"Flow NLL:   Mean={np.mean(nlls):.4f}, Std={np.std(nlls):.4f}, Min={np.min(nlls):.4f}, Max={np.max(nlls):.4f}, P95={np.percentile(nlls, 95):.4f}")
    print(f"Gnd Score:  Mean={np.mean(gnds):.4f}, Std={np.std(gnds):.4f}, Min={np.min(gnds):.4f}, Max={np.max(gnds):.4f}, P95={np.percentile(gnds, 95):.4f}")

if __name__ == "__main__":
    inspect_normals()
