import os
import sys
import cv2
import numpy as np
from PIL import Image
import torch

backend_dir = os.path.dirname(os.path.abspath(__file__))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from models.grounding_dino import GroundingDINODetector

PROMPTS = [
    "surface defect",
    "damaged area",
    "abnormal region",
    "crack",
    "scratch",
    "broken area",
    "contamination"
]

IMAGES = [
    "good_bottle.png",
    "broken_small_bottle.png",
    "broken_large_bottle.png"
]

BOX_THRESHOLD = 0.28
TEXT_THRESHOLD = 0.20

COLORS = [
    (0, 0, 255),    # Red
    (0, 165, 255),  # Orange
    (0, 255, 255),  # Yellow
    (255, 0, 255),  # Magenta
    (255, 255, 0),  # Cyan
    (0, 255, 0),    # Green
    (255, 128, 0)   # Blue
]

def validate_stage1_grounding():
    project_root = os.path.dirname(backend_dir)
    samples_dir = os.path.join(project_root, "data", "samples", "bottle")
    output_dir = os.path.join(project_root, "data", "results", "grounding")
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 80)
    print("STAGE 1 GROUNDING DINO LOCALIZATION VALIDATION")
    print(f"box_threshold = {BOX_THRESHOLD}, text_threshold = {TEXT_THRESHOLD}")
    print("=" * 80)

    detector = GroundingDINODetector(box_threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD)

    all_image_results = {}

    for img_name in IMAGES:
        img_path = os.path.join(samples_dir, img_name)
        if not os.path.isfile(img_path):
            img_path = os.path.join(project_root, "data", "samples", img_name)

        if not os.path.isfile(img_path):
            print(f"[ERROR] Image not found: {img_path}")
            continue

        pil_img = Image.open(img_path).convert("RGB")
        w, h = pil_img.size
        img_area = w * h

        vis_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        print(f"\n=======================================================")
        print(f"IMAGE: {img_name} (Dimensions: {w}x{h}, Area: {img_area})")
        print(f"=======================================================")

        image_records = []
        best_overall_box = None
        best_overall_score = -1.0
        best_overall_label = None
        best_overall_prompt = None

        for idx, prompt in enumerate(PROMPTS):
            res = detector.detect(
                image=pil_img,
                prompts=prompt,
                box_threshold=BOX_THRESHOLD,
                text_threshold=TEXT_THRESHOLD,
                is_product_query=False
            )

            boxes = res.get("boxes", [])
            scores = res.get("scores", [])
            labels = res.get("labels", [])
            best_box = res.get("best_box")
            best_score = float(res.get("best_score", 0.0))

            num_detections = len(boxes)

            if best_box is not None:
                x1, y1, x2, y2 = best_box
                box_w = x2 - x1
                box_h = y2 - y1
                box_area = box_w * box_h
                box_area_ratio = round(box_area / img_area, 4)
            else:
                box_w = 0
                box_h = 0
                box_area = 0
                box_area_ratio = 0.0

            record = {
                "prompt": prompt,
                "num_detections": num_detections,
                "best_score": round(best_score, 4),
                "best_box": best_box,
                "box_area": box_area,
                "image_area": img_area,
                "box_area_ratio": box_area_ratio,
                "boxes": boxes,
                "scores": scores,
                "labels": labels
            }
            image_records.append(record)

            print(f"[PROMPT LOG]")
            print(f"1. prompt: {prompt}")
            print(f"2. number of detections: {num_detections}")
            print(f"3. best score: {best_score:.4f}")
            print(f"4. best bounding box: {best_box if best_box else 'NO_DETECTION'}")
            print(f"5. box area: {box_area}")
            print(f"6. image area: {img_area}")
            print(f"7. box_area_ratio: {box_area_ratio:.4f}")
            print("-" * 50)

            if best_box is not None and best_score > best_overall_score:
                best_overall_score = best_score
                best_overall_box = best_box
                best_overall_label = res.get("best_label", prompt)
                best_overall_prompt = prompt

            # Draw all detections on visualization image
            color = COLORS[idx % len(COLORS)]
            for b, s, l in zip(boxes, scores, labels):
                bx1, by1, bx2, by2 = [int(round(c)) for c in b]
                cv2.rectangle(vis_img, (bx1, by1), (bx2, by2), color, 2)
                tag = f"{prompt}: {s:.2f}"
                cv2.putText(vis_img, tag, (bx1 + 4, max(22, by1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        # Highlight best overall detection
        if best_overall_box is not None:
            bx1, by1, bx2, by2 = best_overall_box
            cv2.rectangle(vis_img, (bx1, by1), (bx2, by2), (0, 0, 255), 3)
            best_tag = f"BEST [{best_overall_prompt}]: {best_overall_score:.2f}"
            cv2.putText(vis_img, best_tag, (bx1, max(38, by1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
        else:
            cv2.putText(vis_img, "NO_DEFECT_DETECTION (th=0.28)", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2, cv2.LINE_AA)

        # Save visualization
        stem = os.path.splitext(img_name)[0]
        vis_path = os.path.join(output_dir, f"{stem}_grounding_validation.png")
        cv2.imwrite(vis_path, vis_img)
        print(f"Saved visualization to: {vis_path}")

        all_image_results[img_name] = {
            "records": image_records,
            "best_overall": {
                "prompt": best_overall_prompt,
                "score": best_overall_score if best_overall_box else 0.0,
                "box": best_overall_box,
                "box_area": (best_overall_box[2]-best_overall_box[0])*(best_overall_box[3]-best_overall_box[1]) if best_overall_box else 0,
                "box_area_ratio": round(((best_overall_box[2]-best_overall_box[0])*(best_overall_box[3]-best_overall_box[1]))/img_area, 4) if best_overall_box else 0.0
            },
            "visualization_path": vis_path
        }

    return all_image_results

if __name__ == "__main__":
    validate_stage1_grounding()
