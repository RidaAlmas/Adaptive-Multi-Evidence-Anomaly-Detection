import os
import cv2
import numpy as np
from PIL import Image
import torch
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

THRESHOLDS = [
    {"name": "production_high", "box_threshold": 0.28, "text_threshold": 0.20},
    {"name": "diagnostic_low", "box_threshold": 0.15, "text_threshold": 0.10}
]

def run_diagnostic():
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(backend_dir)
    results_dir = os.path.join(project_root, "data", "results", "grounding")
    os.makedirs(results_dir, exist_ok=True)
    
    print(f"Results directory: {results_dir}", flush=True)
    
    detector = GroundingDINODetector()
    
    all_results = {}
    
    for thresh_config in THRESHOLDS:
        b_th = thresh_config["box_threshold"]
        t_th = thresh_config["text_threshold"]
        cfg_name = thresh_config["name"]
        print(f"\n==================================================", flush=True)
        print(f"RUNNING CONFIG: {cfg_name} (box_threshold={b_th}, text_threshold={t_th})", flush=True)
        print(f"==================================================", flush=True)
        
        all_results[cfg_name] = {}
        
        for img_name in IMAGES:
            sample_path = os.path.join(project_root, "data", "samples", "bottle", img_name)
            if not os.path.isfile(sample_path):
                sample_path = os.path.join(project_root, "data", "samples", img_name)
            
            pil_img = Image.open(sample_path).convert("RGB")
            w, h = pil_img.size
            img_area = w * h
            
            # Load cv2 image for visualization
            vis_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            
            all_results[cfg_name][img_name] = {
                "dimensions": [w, h],
                "image_area": img_area,
                "prompt_results": {},
                "all_defect_boxes": []
            }
            
            colors = [
                (0, 0, 255),    # Red
                (0, 165, 255),  # Orange
                (0, 255, 255),  # Yellow
                (255, 0, 255),  # Magenta
                (255, 255, 0),  # Cyan
                (0, 255, 0),    # Green
                (255, 128, 0)   # Blue
            ]
            
            best_overall_box = None
            best_overall_score = -1.0
            best_overall_label = None
            best_overall_prompt = None
            
            for idx, prompt in enumerate(PROMPTS):
                res = detector.detect(
                    image=pil_img,
                    prompts=prompt,
                    box_threshold=b_th,
                    text_threshold=t_th,
                    is_product_query=False
                )
                
                boxes = res.get("boxes", [])
                scores = res.get("scores", [])
                labels = res.get("labels", [])
                best_box = res.get("best_box")
                best_score = res.get("best_score", 0.0)
                best_label = res.get("best_label", "")
                
                all_results[cfg_name][img_name]["prompt_results"][prompt] = {
                    "num_detections": len(boxes),
                    "boxes": boxes,
                    "scores": scores,
                    "labels": labels,
                    "best_box": best_box,
                    "best_score": best_score,
                    "best_label": best_label if best_box else "NO_DEFECT_DETECTION"
                }
                
                print("[GROUNDING TEST]", flush=True)
                print(f"Image: {img_name}", flush=True)
                print(f"Prompt: {prompt}", flush=True)
                print(f"Number of detections: {len(boxes)}", flush=True)
                print(f"Best box: {best_box if best_box else 'NO_DEFECT_DETECTION'}", flush=True)
                print(f"Best score: {best_score if best_box else 0.0:.4f}", flush=True)
                print(f"Best label: {best_label if best_box else 'NO_DEFECT_DETECTION'}", flush=True)
                
                # Check for overall best box
                if best_box and best_score > best_overall_score:
                    best_overall_score = best_score
                    best_overall_box = best_box
                    best_overall_label = best_label
                    best_overall_prompt = prompt
                
                # Draw detections on image for visualization
                color = colors[idx % len(colors)]
                for b, s, l in zip(boxes, scores, labels):
                    bx1, by1, bx2, by2 = [int(round(c)) for c in b]
                    cv2.rectangle(vis_img, (bx1, by1), (bx2, by2), color, 2)
                    tag = f"{prompt}: {s:.2f}"
                    cv2.putText(vis_img, tag, (bx1 + 4, max(20, by1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            
            # Print final selected defect box details
            print("--- Final Defect Box Summary ---", flush=True)
            if best_overall_box:
                x1, y1, x2, y2 = best_overall_box
                box_w = x2 - x1
                box_h = y2 - y1
                box_area = box_w * box_h
                box_ratio = box_area / img_area
                print(f"Selected Box: x1={x1}, y1={y1}, x2={x2}, y2={y2}", flush=True)
                print(f"box_width: {box_w}", flush=True)
                print(f"box_height: {box_h}", flush=True)
                print(f"box_area: {box_area}", flush=True)
                print(f"image_area: {img_area}", flush=True)
                print(f"box_area_ratio: {box_ratio:.4f}", flush=True)
                print(f"best_score: {best_overall_score:.4f}", flush=True)
                print(f"best_prompt: {best_overall_prompt}", flush=True)
                
                # Draw thick highlight around the best selected defect box
                cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(
                    vis_img,
                    f"BEST DEFECT ({best_overall_prompt}): {best_overall_score:.2f}",
                    (x1, max(35, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA
                )
            else:
                print("Selected Box: NO_DEFECT_DETECTION", flush=True)
                cv2.putText(
                    vis_img,
                    "NO_DEFECT_DETECTION",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 200, 0),
                    2,
                    cv2.LINE_AA
                )
            
            # Save visualization (for the diagnostic_low config or production_high config)
            base_stem = os.path.splitext(img_name)[0]
            if cfg_name == "diagnostic_low":
                out_path = os.path.join(results_dir, f"{base_stem}_grounding_diagnostic.png")
            else:
                out_path = os.path.join(results_dir, f"{base_stem}_grounding.png")
            
            cv2.imwrite(out_path, vis_img)
            print(f"Saved visualization to: {out_path}", flush=True)

if __name__ == "__main__":
    run_diagnostic()
