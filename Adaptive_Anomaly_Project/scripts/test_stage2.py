"""
Stage 2 Test Script: Multi-Modal Normality Verification
Evaluates candidate regions on:
1. good_bottle.png
2. broken_small_bottle.png
3. broken_large_bottle.png

Produces formatted terminal output and visual artifacts under data/results/stage2/
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2

current_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(current_dir) if os.path.basename(current_dir) == "scripts" else current_dir
backend_dir = os.path.join(project_dir, "backend")

for p in [project_dir, backend_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

# pyrefly: ignore [missing-import]
from models.grounding_dino import GroundingDINODetector
from src.verification.normality_verifier import NormalityVerifier


def run_stage2_test(
    samples_dir: str = None,
    output_dir: str = None,
    decision_threshold: float = 0.355
):
    if samples_dir is None:
        samples_dir = os.path.join(project_dir, "data", "samples")

    if output_dir is None:
        output_dir = os.path.join(project_dir, "data", "results", "stage2")

    os.makedirs(output_dir, exist_ok=True)

    test_images = [
        "good_bottle.png",
        "broken_small_bottle.png",
        "broken_large_bottle.png"
    ]

    # Initialize models
    detector = GroundingDINODetector()
    verifier = NormalityVerifier(decision_threshold=decision_threshold)

    diagnostic_prompts = [
        "surface defect",
        "damaged area",
        "abnormal region",
        "crack",
        "scratch",
        "broken area",
        "contamination"
    ]

    print("=" * 65)
    print("STAGE 2 MULTI-MODAL NORMALITY VERIFICATION TEST")
    print(f"Decision Threshold: {decision_threshold:.4f}")
    print("=" * 65)

    all_results = []

    for img_name in test_images:
        img_path = os.path.join(samples_dir, img_name)
        if not os.path.exists(img_path):
            img_path = os.path.join(samples_dir, "bottle", img_name)
        if not os.path.exists(img_path):
            print(f"Error: {img_name} not found at {img_path}")
            continue

        pil_img = Image.open(img_path).convert("RGB")
        w, h = pil_img.size

        # 1. Grounding DINO candidate localization across defect prompts
        best_overall_box = None
        best_overall_score = 0.0
        best_overall_label = "None"

        for pmt in diagnostic_prompts:
            res = detector.detect(
                image=pil_img,
                prompts=pmt,
                box_threshold=0.25,
                text_threshold=0.15,
                is_product_query=False
            )
            box = res.get("best_box")
            score = float(res.get("best_score", 0.0))
            if box and score > best_overall_score:
                best_overall_box = box
                best_overall_score = score
                best_overall_label = res.get("best_label", pmt)

        # 2. Stage 2 Multi-Modal Normality Verification
        verif_res = verifier.verify_candidate_region(
            image_pil=pil_img,
            candidate_box=best_overall_box,
            grounding_score=best_overall_score,
            grounding_label=best_overall_label
        )

        detected_flag = "true" if best_overall_box is not None else "false"
        score_val = f"{best_overall_score:.4f}"
        mem_sim = f"{verif_res['memory_similarity']:.4f}"
        mem_dev = f"{verif_res.get('memory_deviation', 1.0 - verif_res['memory_similarity']):.4f}"
        nearest_img = verif_res["nearest_memory_image"]
        flow_nll = f"{verif_res.get('flow_nll', -verif_res['flow_log_likelihood']):.4f}"
        flow_ll = f"{verif_res['flow_log_likelihood']:.4f}"
        flow_score = f"{verif_res['flow_anomaly_score']:.4f}"
        comb_score = f"{verif_res['combined_anomaly_score']:.4f}"
        final_dec = verif_res["decision"]
        emb_dim = verif_res.get("embedding_dim", 768)
        crop_size_str = f"{verif_res['crop_size'][0]}x{verif_res['crop_size'][1]}"
        box_str = str(verif_res['box'])
        contribs = verif_res.get("contributions", {})

        # Print exact requested format
        print(f"\nImage: {img_name}")
        print(f"Grounding score: {score_val}")
        print(f"Bounding box: {box_str}")
        print(f"Crop size: {crop_size_str}")
        print(f"DINOv2 embedding dimension: {emb_dim}")
        print(f"Nearest normal image: {nearest_img}")
        print(f"FAISS similarity: {mem_sim}")
        print(f"Memory deviation: {mem_dev}")
        print(f"Flow NLL: {flow_nll}")
        print(f"Flow log likelihood: {flow_ll}")
        print(f"Flow anomaly score: {flow_score}")
        print(f"Diagnostic contributions:")
        print(f"    grounding contribution:        {contribs.get('grounding', 0.0):+.4f}")
        print(f"    memory-normality contribution: {contribs.get('memory_normality', 0.0):+.4f}")
        print(f"    flow-anomaly contribution:     {contribs.get('flow_anomaly', 0.0):+.4f}")
        print(f"Calibrated anomaly score: {comb_score}")
        print(f"Threshold: {decision_threshold:.4f}")
        print(f"Decision: {final_dec}")
        print("-" * 50)

        # 3. Create Visualization
        vis_img = pil_img.copy()
        draw = ImageDraw.Draw(vis_img)

        # Draw box
        box_color = (255, 0, 0) if final_dec == "ANOMALY" else (0, 200, 0)
        if best_overall_box is not None:
            bx1, by1, bx2, by2 = best_overall_box
            for off in range(3):
                draw.rectangle([bx1 - off, by1 - off, bx2 + off, by2 + off], outline=box_color)

        # Top diagnostic banner
        banner_h = 100
        banner_img = Image.new("RGB", (w, h + banner_h), color=(20, 20, 20))
        banner_img.paste(vis_img, (0, 0))
        bdraw = ImageDraw.Draw(banner_img)

        banner_text_1 = f"Image: {img_name} | Decision: {final_dec} (Calibrated Score: {comb_score} | Threshold: {decision_threshold:.4f})"
        banner_text_2 = f"Grounding: {score_val} | FAISS Sim: {mem_sim} | Flow NLL: {flow_nll} | Flow Anom: {flow_score}"

        bdraw.rectangle([0, h, w, h + banner_h], fill=(30, 30, 30))
        bdraw.text((20, h + 15), banner_text_1, fill=box_color)
        bdraw.text((20, h + 50), banner_text_2, fill=(220, 220, 220))

        stem = os.path.splitext(img_name)[0]
        out_vis_path = os.path.join(output_dir, f"{stem}_stage2.png")
        banner_img.save(out_vis_path)

        all_results.append({
            "image": img_name,
            "grounding_score": best_overall_score,
            "bounding_box": best_overall_box,
            "embedding_dim": emb_dim,
            "nearest_normal_image": nearest_img,
            "memory_similarity": verif_res["memory_similarity"],
            "memory_deviation": verif_res.get("memory_deviation", 1.0 - verif_res["memory_similarity"]),
            "flow_nll": verif_res.get("flow_nll", -verif_res["flow_log_likelihood"]),
            "flow_anomaly_score": verif_res["flow_anomaly_score"],
            "calibrated_anomaly_score": verif_res["combined_anomaly_score"],
            "threshold": decision_threshold,
            "decision": final_dec,
            "vis_path": out_vis_path
        })

    print(f"\n[Stage 2] Test complete. Visualizations saved in: {output_dir}")
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 2 Multi-Modal Normality Verification Test")
    parser.add_argument("--samples-dir", default=None, help="Directory containing test samples")
    parser.add_argument("--output-dir", default=None, help="Output directory for visualizations")
    parser.add_argument("--threshold", type=float, default=0.355, help="Decision threshold")
    args = parser.parse_args()

    run_stage2_test(
        samples_dir=args.samples_dir,
        output_dir=args.output_dir,
        decision_threshold=args.threshold
    )
