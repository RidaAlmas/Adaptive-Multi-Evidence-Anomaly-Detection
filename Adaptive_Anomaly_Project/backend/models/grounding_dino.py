import os
import torch
import numpy as np
from PIL import Image
from typing import Dict, Any, List, Optional, Tuple, Union
import io
import warnings

# Suppress known future warnings from transformers regarding label keys
warnings.filterwarnings("ignore", category=FutureWarning)

DEFECT_KEYWORDS = {
    "defect", "damage", "crack", "scratch", "broken",
    "contamination", "abnormal", "chip", "flaw"
}

GENERIC_CONTAINER_LABELS = {"area", "region", "surface", "image", "background"}

class GroundingDINODetector:
    """
    Open-Vocabulary Object and Defect Detector using Grounding DINO via Hugging Face Transformers.
    
    Default model: IDEA-Research/grounding-dino-tiny (CPU-friendly)
    Configurable to: IDEA-Research/grounding-dino-base
    """

    DEFAULT_DEFECT_PROMPT = "surface defect. damaged area. abnormal region. scratch. crack. contamination."
    EXTENDED_DEFECT_PROMPT = "crack. scratch. broken area. contamination. damaged surface."
    DEFAULT_PRODUCT_PROMPT = "bottle."

    def __init__(
        self,
        model_name: str = "IDEA-Research/grounding-dino-tiny",
        box_threshold: float = 0.25,
        text_threshold: float = 0.15,
        device: Optional[torch.device] = None
    ):
        self.model_name = model_name
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = None
        self.model = None
        self.load_model()

    def load_model(self):
        """Loads Grounding DINO processor and model from Hugging Face."""
        print("[GroundingDINO] Loading model...")
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_name).to(self.device)
        self.model.eval()
        print("[GroundingDINO] Model loaded.")

    def _prepare_image(self, image: Union[Image.Image, np.ndarray, str, bytes]) -> Tuple[Image.Image, Tuple[int, int]]:
        """Converts input image to PIL RGB and returns (PIL_image, (height, width))."""
        if isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
        elif isinstance(image, np.ndarray):
            pil_img = Image.fromarray(image).convert("RGB")
        elif isinstance(image, str):
            pil_img = Image.open(image).convert("RGB")
        elif isinstance(image, bytes):
            pil_img = Image.open(io.BytesIO(image)).convert("RGB")
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")
        
        w, h = pil_img.size
        return pil_img, (h, w)

    def select_best_detection(
        self,
        boxes: List[List[float]],
        scores: List[float],
        labels: List[str]
    ) -> Tuple[Optional[List[int]], float, str]:
        """
        Selects candidate detection with highest confidence score.
        If detections list is empty, returns (None, 0.0, "").
        """
        if not scores:
            return None, 0.0, ""

        best_idx = int(np.argmax(scores))
        best_box = [int(round(coord)) for coord in boxes[best_idx]]
        best_score = float(scores[best_idx])
        best_label = str(labels[best_idx])
        return best_box, best_score, best_label

    def detect(
        self,
        image: Union[Image.Image, np.ndarray, str, bytes],
        prompts: Optional[str] = None,
        box_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None,
        is_product_query: bool = False
    ) -> Dict[str, Any]:
        """
        Runs open-vocabulary detection using Grounding DINO.
        
        Returns:
        {
            "boxes": [[x1, y1, x2, y2], ...],
            "scores": [float, ...],
            "labels": [str, ...],
            "best_box": [x1, y1, x2, y2] or None,
            "best_score": float,
            "best_label": str
        }
        """
        pil_img, (orig_h, orig_w) = self._prepare_image(image)
        if isinstance(prompts, (list, tuple)):
            prompt_text = ". ".join(p.strip().rstrip(".") for p in prompts) + "."
        elif isinstance(prompts, str):
            prompt_text = prompts.strip()
            if not prompt_text.endswith("."):
                prompt_text += "."
        else:
            prompt_text = self.DEFAULT_DEFECT_PROMPT

        b_thresh = box_threshold if box_threshold is not None else self.box_threshold
        t_thresh = text_threshold if text_threshold is not None else self.text_threshold
        prompt_formatted = prompt_text

        inputs = self.processor(images=pil_img, text=prompt_formatted, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=b_thresh,
            text_threshold=t_thresh,
            target_sizes=[(orig_h, orig_w)]
        )[0]

        raw_boxes = results.get("boxes", torch.empty((0, 4)))
        raw_scores = results.get("scores", torch.empty((0,)))
        raw_labels = results.get("text_labels", results.get("labels", []))

        boxes: List[List[float]] = []
        scores: List[float] = []
        labels: List[str] = []

        total_area = orig_h * orig_w

        if len(raw_scores) > 0:
            for i in range(len(raw_scores)):
                box = raw_boxes[i].cpu().tolist()
                score = float(raw_scores[i].cpu().item())
                label = str(raw_labels[i]) if i < len(raw_labels) else "defect"
                
                x1 = max(0, min(orig_w, box[0]))
                y1 = max(0, min(orig_h, box[1]))
                x2 = max(0, min(orig_w, box[2]))
                y2 = max(0, min(orig_h, box[3]))
                
                box_w = x2 - x1
                box_h = y2 - y1
                box_area = box_w * box_h
                
                if box_w <= 10 or box_h <= 10:
                    continue

                if not is_product_query:
                    # Defect box validation:
                    # 1. Reject full-image canvas bounding boxes (> 75% of total image area)
                    if box_area >= 0.75 * total_area:
                        continue
                    
                    label_lower = label.lower().strip()
                    # Map matched generic prompt subtokens to full prompt phrase
                    if label_lower in ["area", "region"]:
                        label = "abnormal region"
                    elif label_lower == "defect":
                        label = "surface defect"

                boxes.append([x1, y1, x2, y2])
                scores.append(round(score, 4))
                labels.append(label)

        best_box, best_score, best_label = self.select_best_detection(boxes, scores, labels)

        return {
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
            "best_box": best_box,
            "best_score": round(best_score, 4),
            "best_label": best_label
        }

    def detect_product_roi(
        self,
        image: Union[Image.Image, np.ndarray, str, bytes],
        product_name: str = "bottle"
    ) -> List[int]:
        """
        Detects product bounding box (e.g. 'bottle').
        Distinguished from defect_box: used strictly for foreground product ROI localization.
        """
        pil_img, (h, w) = self._prepare_image(image)
        prompt = f"{product_name}."

        result = self.detect(
            image=pil_img,
            prompts=prompt,
            box_threshold=0.20,
            text_threshold=0.15,
            is_product_query=True
        )

        if result["best_box"] is not None:
            x1, y1, x2, y2 = result["best_box"]
            pad_x = int((x2 - x1) * 0.02)
            pad_y = int((y2 - y1) * 0.02)
            return [
                max(0, x1 - pad_x),
                max(0, y1 - pad_y),
                min(w, x2 + pad_x),
                min(h, y2 + pad_y)
            ]

        # Centered default fallback if product prompt misses
        return [int(w * 0.05), int(h * 0.05), int(w * 0.95), int(h * 0.95)]

    def debug_detect(
        self,
        image_path: str,
        prompt: Optional[Union[str, List[str]]] = None,
        box_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None,
        output_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Independent Grounding DINO debugging & localization verification.
        Loads original image, runs detection without fallback to product ROI,
        saves visualization under output_dir (default: data/debug_outputs/),
        and prints formatted debug information.
        """
        import cv2

        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Image not found at path: {image_path}")

        orig_pil = Image.open(image_path).convert("RGB")
        w, h = orig_pil.size

        # Determine prompt
        if prompt is None:
            prompt_used = self.DEFAULT_DEFECT_PROMPT
        elif isinstance(prompt, (list, tuple)):
            prompt_used = ". ".join(p.strip().rstrip(".") for p in prompt) + "."
        else:
            prompt_used = prompt.strip()
            if not prompt_used.endswith("."):
                prompt_used += "."

        b_thresh = box_threshold if box_threshold is not None else self.box_threshold
        t_thresh = text_threshold if text_threshold is not None else self.text_threshold

        res = self.detect(
            image=orig_pil,
            prompts=prompt_used,
            box_threshold=b_thresh,
            text_threshold=t_thresh,
            is_product_query=False
        )

        boxes = res.get("boxes", [])
        scores = res.get("scores", [])
        labels = res.get("labels", [])
        best_box = res.get("best_box")
        best_score = float(res.get("best_score", 0.0))
        passed_threshold = bool(best_box is not None and best_score >= b_thresh)

        # Prepare visualization
        if output_dir is None:
            backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            project_root = backend_dir  # In case backend is at root or subfolder
            candidate = os.path.join(os.path.dirname(backend_dir), "data", "debug_outputs")
            if os.path.isdir(os.path.dirname(backend_dir)):
                output_dir = candidate
            else:
                output_dir = os.path.join(backend_dir, "data", "debug_outputs")
        os.makedirs(output_dir, exist_ok=True)

        sample_name = os.path.basename(image_path)
        sample_stem = os.path.splitext(sample_name)[0]
        vis_filename = f"{sample_stem}_grounding.png"
        visualization_path = os.path.join(output_dir, vis_filename)

        vis_img = cv2.cvtColor(np.array(orig_pil), cv2.COLOR_RGB2BGR)

        # Draw all candidate detections in cyan
        for b, s, l in zip(boxes, scores, labels):
            x1, y1, x2, y2 = [int(round(coord)) for coord in b]
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), (255, 255, 0), 2)
            caption = f"{l}: {s:.2f}"
            cv2.putText(vis_img, caption, (x1 + 4, max(20, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)

        # Highlight best detection in bright red with thicker border
        if best_box is not None:
            bx1, by1, bx2, by2 = best_box
            cv2.rectangle(vis_img, (bx1, by1), (bx2, by2), (0, 0, 255), 3)
            best_caption = f"BEST [{res.get('best_label', 'defect')}]: {best_score:.2f}"
            cv2.putText(vis_img, best_caption, (bx1, max(38, by1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
        else:
            cv2.putText(vis_img, f"NO_DEFECT_DETECTION (th={b_thresh:.2f})", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2, cv2.LINE_AA)

        cv2.imwrite(visualization_path, vis_img)

        # Formatted debug print
        print("[GROUNDING DEBUG]", flush=True)
        print(f"sample: {sample_name}", flush=True)
        print(f"image_size: [{w}, {h}]", flush=True)
        print(f"prompt: {prompt_used}", flush=True)
        print(f"num_detections: {len(boxes)}", flush=True)
        print(f"boxes: {boxes}", flush=True)
        print(f"scores: {scores}", flush=True)
        print(f"labels: {labels}", flush=True)
        print(f"best_box: {best_box}", flush=True)
        print(f"best_score: {best_score}", flush=True)
        print(f"detection_threshold: {b_thresh}", flush=True)
        print(f"visualization_path: {visualization_path}", flush=True)

        return {
            "original_image_path": os.path.abspath(image_path),
            "image_width": w,
            "image_height": h,
            "image_size": [w, h],
            "prompt": prompt_used,
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
            "best_box": best_box,
            "best_score": best_score,
            "passed_threshold": passed_threshold,
            "detection_threshold": b_thresh,
            "num_detections": len(boxes),
            "visualization_path": visualization_path
        }

