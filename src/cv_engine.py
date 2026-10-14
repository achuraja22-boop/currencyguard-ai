"""
Computer Vision Engine for Indian Rupee (INR) Banknote Security Feature Verification.
Analyzes:
1. Denomination & Color Palette (Stone Grey ₹500, Magenta ₹2000, Yellow ₹200, Lavender ₹100)
2. Aspect Ratio & Geometric Dimensions
3. Windowed Magnetic Security Thread with Color Shift
4. Mahatma Gandhi Watermark Region & Gradation Density
5. Tactile Angular Bleed Lines & Edge Printing
6. Microprinting & Intaglio Sharpness (Laplacian Blur Detection)
7. Wavelet Transform Statistical Features for ML ensemble classification
"""

import os
import base64
import cv2
import numpy as np
from PIL import Image
from io import BytesIO

import json
import joblib
import torch
import torchvision.transforms as transforms
from torchvision import models

from src.currency_spec import INR_DENOMINATIONS, SECURITY_WEIGHTS
from src.wavelet_extractor import WaveletFeatureExtractor
from src.ml_engine import BanknoteMLEngine
from src.research_paper_engine import ResearchPaperDetector

CLASS_MAPPING_TO_DENOM = {
    "five_hundred": "500",
    "two_thousand": "2000",
    "two_hundred": "200",
    "hundred_new": "100",
    "hundred_old": "100",
    "fifty_new": "50",
    "fifty_old": "50",
    "twenty_new": "20",
    "twenty_old": "20",
    "ten_new": "10",
    "ten_old": "10"
}

class BanknoteCVEngine:
    """Computer Vision Inspector for RBI Mahatma Gandhi New Series Banknotes."""

    def __init__(self, ml_engine=None):
        self.wavelet_extractor = WaveletFeatureExtractor()
        self.paper_detector = ResearchPaperDetector()
        if ml_engine is None:
            self.ml_engine = BanknoteMLEngine()
            self.ml_engine.load_models()
        else:
            self.ml_engine = ml_engine

        # Load Deep Learning Denomination Classifier
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.deep_classifier = None
        self.deep_metadata = None
        self.deep_feature_extractor = None
        self._init_deep_classifier()

    def _init_deep_classifier(self):
        """Initializes pre-trained MobileNetV3 and trained classifier head."""
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, 'models', 'deep_denomination_classifier.pkl')
        meta_path = os.path.join(base_dir, 'models', 'deep_denomination_metadata.json')

        if os.path.exists(model_path) and os.path.exists(meta_path):
            try:
                self.deep_classifier = joblib.load(model_path)
                with open(meta_path, 'r') as f:
                    self.deep_metadata = json.load(f)

                extractor = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
                extractor.classifier = torch.nn.Identity()
                extractor.eval()
                extractor.to(self.device)
                self.deep_feature_extractor = extractor

                self.deep_transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
            except Exception as e:
                print(f"Warning: Could not initialize deep classifier: {e}")

    def load_image(self, file_source):
        """
        Loads an image from filepath, bytes, or file-like object into BGR numpy array.
        Automatically normalizes orientation so note is horizontal.
        """
        if isinstance(file_source, str):
            img = cv2.imread(file_source)
            if img is None:
                raise ValueError(f"Could not read image from path: {file_source}")
        elif isinstance(file_source, bytes):
            nparr = np.frombuffer(file_source, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        elif hasattr(file_source, 'read'):
            bytes_data = file_source.read()
            nparr = np.frombuffer(bytes_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        elif isinstance(file_source, np.ndarray):
            img = file_source.copy()
        else:
            raise TypeError("Unsupported image source type.")

        if img is None:
            raise ValueError("Failed to decode image data.")

        # Auto-orientation: if smartphone camera took vertical photo, rotate to horizontal
        h, w = img.shape[:2]
        if h > w * 1.05:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

        return img

    def identify_denomination(self, img):
        """
        Identifies denomination using Deep Learning MobileNetV3 (if available)
        with fallback to HSV color profiling.
        """
        if self.deep_classifier is not None and self.deep_feature_extractor is not None:
            try:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                tensor = self.deep_transform(pil_img).unsqueeze(0).to(self.device)

                with torch.no_grad():
                    feat = self.deep_feature_extractor(tensor).cpu().numpy().flatten().reshape(1, -1)

                pred_idx = int(self.deep_classifier.predict(feat)[0])
                probs = self.deep_classifier.predict_proba(feat)[0]
                pred_prob = float(probs[pred_idx])

                classes = self.deep_metadata["classes"]
                predicted_class = classes[pred_idx]
                denom_key = CLASS_MAPPING_TO_DENOM.get(predicted_class, "500")

                return denom_key, round(pred_prob * 100, 2)
            except Exception as e:
                print(f"Deep identification fallback to color: {e}")

        # Fallback to HSV color histogram matching
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        scores = {}
        for denom, spec in INR_DENOMINATIONS.items():
            hr = spec.get("hsv_range")
            if not hr:
                continue
            mask = cv2.inRange(
                hsv,
                np.array([hr["h_min"], hr["s_min"], hr["v_min"]]),
                np.array([hr["h_max"], hr["s_max"], hr["v_max"]])
            )
            pixel_ratio = np.sum(mask > 0) / (img.shape[0] * img.shape[1])
            scores[denom] = float(pixel_ratio)
            
        best_denom = max(scores, key=scores.get) if scores else "500"
        match_confidence = min(100.0, max(20.0, scores.get(best_denom, 0.1) * 220.0))
        return best_denom, round(match_confidence, 2)

    def analyze_aspect_ratio(self, img, denom_spec):
        """
        Verifies if note geometry and aspect ratio match RBI specification.
        """
        h, w = img.shape[:2]
        current_ratio = float(w) / float(h)
        target_ratio = denom_spec["aspect_ratio"]
        deviation = abs(current_ratio - target_ratio) / target_ratio
        
        # Deviation within 8% is acceptable
        if deviation <= 0.08:
            score = 100.0 - (deviation / 0.08) * 15.0
            status = "PASS"
            msg = f"Aspect ratio {current_ratio:.2f} matches standard RBI specification (~{target_ratio:.2f})."
        elif deviation <= 0.16:
            score = 75.0 - ((deviation - 0.08) / 0.08) * 35.0
            status = "WARNING"
            msg = f"Slight dimensional skew detected: ratio {current_ratio:.2f} vs expected {target_ratio:.2f}."
        else:
            score = max(10.0, 40.0 - (deviation * 40.0))
            status = "FAIL"
            msg = f"Abnormal aspect ratio {current_ratio:.2f}. Expected {target_ratio:.2f}."

        return {
            "score": round(score, 1),
            "status": status,
            "measured_ratio": round(current_ratio, 2),
            "target_ratio": round(target_ratio, 2),
            "deviation_pct": round(deviation * 100, 2),
            "details": msg
        }

    def analyze_security_thread(self, img, denom_spec):
        """
        Inspects the windowed security thread region.
        In authentic notes:
        - Segmented windowed pattern (dashes)
        - Distinct color presence (green/blue tones)
        - High vertical gradient variance
        """
        h, w = img.shape[:2]
        thread_cfg = denom_spec["security_thread"]
        x1 = int(w * thread_cfg["relative_x_start"])
        x2 = int(w * thread_cfg["relative_x_end"])
        
        thread_roi = img[:, x1:x2]
        if thread_roi.size == 0:
            return {"score": 0.0, "status": "FAIL", "details": "Security thread ROI not found."}
            
        hsv_roi = cv2.cvtColor(thread_roi, cv2.COLOR_BGR2HSV)
        # Check green-to-blue spectrum
        green_mask = cv2.inRange(hsv_roi, np.array([35, 40, 40]), np.array([90, 255, 255]))
        blue_mask = cv2.inRange(hsv_roi, np.array([90, 40, 40]), np.array([135, 255, 255]))
        color_presence = (np.sum(green_mask > 0) + np.sum(blue_mask > 0)) / thread_roi.size
        
        # Analyze vertical segmentation (windowed dashes)
        gray_roi = cv2.cvtColor(thread_roi, cv2.COLOR_BGR2GRAY)
        vertical_profile = np.mean(gray_roi, axis=1)
        profile_variance = np.var(vertical_profile)
        
        # Zero crossings or local peaks indicating dashes
        diff = np.diff(vertical_profile)
        peaks = np.where(np.abs(diff) > 12)[0]
        window_count = len(peaks)
        
        score = 0.0
        # Authentic criteria: multiple dashes and distinct color presence
        if window_count >= 4 and (profile_variance > 20 or color_presence > 0.08):
            score = 92.0
            if color_presence > 0.04:
                score += 8.0
            status = "PASS"
            msg = f"Authentic windowed metallic thread detected with {window_count} transition intervals."
        elif window_count >= 2:
            score = 65.0
            status = "WARNING"
            msg = "Faint or continuous thread detected; windowed gaps partially irregular."
        else:
            score = 25.0
            status = "FAIL"
            msg = "Missing or unsegmented security thread. Counterfeit indicator."

        return {
            "score": round(min(100.0, score), 1),
            "status": status,
            "window_count": int(window_count),
            "profile_variance": round(float(profile_variance), 2),
            "color_presence_pct": round(float(color_presence * 100), 2),
            "roi_box": [x1, 0, x2 - x1, h],
            "details": msg
        }

    def analyze_watermark_region(self, img, denom_spec):
        """
        Inspects the Mahatma Gandhi watermark and electrotype numeral region.
        Genuine watermark exhibits continuous tone gradient with subtle local variance.
        Flat paper (copier print) has near-zero internal gradient, while crude prints show harsh lines.
        """
        h, w = img.shape[:2]
        roi_cfg = denom_spec["watermark_roi"]
        x1 = int(w * roi_cfg["x_start"])
        x2 = int(w * roi_cfg["x_end"])
        y1 = int(h * roi_cfg["y_start"])
        y2 = int(h * roi_cfg["y_end"])
        
        wm_roi = img[y1:y2, x1:x2]
        if wm_roi.size == 0:
            return {"score": 0.0, "status": "FAIL", "details": "Watermark ROI out of bounds."}
            
        gray_roi = cv2.cvtColor(wm_roi, cv2.COLOR_BGR2GRAY)
        
        # Calculate local gradient standard deviation
        sobelx = cv2.Sobel(gray_roi, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray_roi, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(sobelx**2 + sobely**2)
        grad_mean = float(np.mean(gradient_mag))
        grad_std = float(np.std(gradient_mag))
        
        # Genuine watermark gradient values: soft tonal variation
        if (grad_mean >= 10.0 or grad_std >= 10.0) and grad_mean <= 85.0:
            score = 95.0
            status = "PASS"
            msg = "Natural tonal gradient detected matching genuine Mahatma Gandhi watermark window."
        elif grad_mean < 10.0 and grad_std < 10.0:
            score = 25.0
            status = "FAIL"
            msg = "Watermark window is unnaturally flat/opaque. Characteristic of plain paper photocopy."
        else:
            score = 55.0
            status = "WARNING"
            msg = "Harsh contrast or surface noise in watermark window. Possible superficial overlay."

        return {
            "score": round(score, 1),
            "status": status,
            "gradient_mean": round(grad_mean, 2),
            "gradient_std": round(grad_std, 2),
            "roi_box": [x1, y1, x2 - x1, y2 - y1],
            "details": msg
        }

    def analyze_print_sharpness(self, img, denom_spec):
        """
        Analyzes microprinting quality and print sharpness using Laplacian variance.
        Counterfeit inkjet/laser notes suffer from blur and lack intaglio crispness.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        
        target_min = denom_spec.get("min_sharpness_score", 120.0)
        
        if laplacian_var >= target_min:
            score = min(100.0, 85.0 + ((laplacian_var - target_min) / 100.0) * 15.0)
            status = "PASS"
            msg = f"High micro-print sharpness ({laplacian_var:.1f}). Consistent with genuine intaglio printing."
        elif laplacian_var >= (target_min * 0.65):
            score = 65.0
            status = "WARNING"
            msg = f"Moderate print sharpness ({laplacian_var:.1f}). Slight softening or camera focus blur."
        else:
            score = max(15.0, (laplacian_var / target_min) * 50.0)
            status = "FAIL"
            msg = f"Low resolution or blurred linework ({laplacian_var:.1f}). Matches standard commercial printer output."

        return {
            "score": round(score, 1),
            "status": status,
            "laplacian_variance": round(laplacian_var, 2),
            "threshold_min": target_min,
            "details": msg
        }

    def analyze_bleed_lines(self, img, denom_spec):
        """
        Verifies presence of angular bleed lines on the left and right border edges.
        """
        h, w = img.shape[:2]
        bleed_cfg = denom_spec["bleed_lines"]
        expected_count = bleed_cfg["count"]
        
        # Left and right border crops
        left_border = img[:, :int(w * 0.08)]
        right_border = img[:, int(w * 0.92):]
        
        left_gray = cv2.cvtColor(left_border, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right_border, cv2.COLOR_BGR2GRAY)
        
        # Edge detection oriented for diagonal strokes
        kernel_diag = np.array([
            [-1, -1,  2],
            [-1,  2, -1],
            [ 2, -1, -1]
        ], dtype=np.float32)
        
        left_filt = cv2.filter2D(left_gray, -1, kernel_diag)
        right_filt = cv2.filter2D(right_gray, -1, kernel_diag)
        
        left_energy = float(np.mean(left_filt > 60))
        right_energy = float(np.mean(right_filt > 60))
        avg_energy = (left_energy + right_energy) / 2.0
        
        if avg_energy > 0.018:
            score = 94.0
            status = "PASS"
            msg = f"Intaglio tactile bleed lines verified on both borders ({bleed_cfg['pattern']})."
        elif avg_energy > 0.008:
            score = 65.0
            status = "WARNING"
            msg = "Faint border markings detected; tactile line count could not be fully resolved."
        else:
            score = 25.0
            status = "FAIL"
            msg = f"Missing tactile bleed lines on border margins. Expected {expected_count} lines."

        return {
            "score": round(score, 1),
            "status": status,
            "expected_count": expected_count,
            "detected_energy": round(avg_energy * 100, 2),
            "details": msg
        }

    def full_verification(self, file_source, specified_denomination=None):
        """
        Runs complete forensic inspection:
        - Image loading & preprocessing
        - Denomination identification
        - Security feature checks (thread, watermark, sharpness, bleed lines, aspect ratio)
        - Wavelet feature extraction & ML ensemble prediction
        - Overall composite authenticity calculation
        - Annotated visual image generation
        """
        img = self.load_image(file_source)
        h, w = img.shape[:2]
        
        # Identify denomination
        detected_denom, denom_confidence = self.identify_denomination(img)
        denom_to_use = specified_denomination if specified_denomination in INR_DENOMINATIONS else detected_denom
        denom_spec = INR_DENOMINATIONS[denom_to_use]
        
        # Security Feature Checks
        aspect_res = self.analyze_aspect_ratio(img, denom_spec)
        thread_res = self.analyze_security_thread(img, denom_spec)
        watermark_res = self.analyze_watermark_region(img, denom_spec)
        sharpness_res = self.analyze_print_sharpness(img, denom_spec)
        bleed_res = self.analyze_bleed_lines(img, denom_spec)
        
        # Wavelet ML Classification
        wavelet_features = self.wavelet_extractor.extract(img)
        ml_prediction = self.ml_engine.predict(wavelet_features["features_list"])
        
        # Compute Weighted Security Score
        cv_scores = {
            "security_thread": thread_res["score"],
            "watermark": watermark_res["score"],
            "print_sharpness": sharpness_res["score"],
            "color_fidelity": min(100.0, denom_confidence),
            "bleed_lines": bleed_res["score"],
            "aspect_ratio": aspect_res["score"]
        }
        
        weighted_cv_score = sum(cv_scores[k] * SECURITY_WEIGHTS[k] for k in SECURITY_WEIGHTS)
        
        # Blend CV score (60%) with ML Wavelet ensemble score (40%)
        ml_auth_score = ml_prediction["overall_authenticity_score"]
        composite_authenticity = (weighted_cv_score * 0.60) + (ml_auth_score * 0.40)
        
        # Final Verdict
        if composite_authenticity >= 78.0 and thread_res["status"] != "FAIL":
            verdict = "GENUINE / AUTHENTIC"
            verdict_code = "AUTHENTIC"
            badge_color = "#10B981"  # Emerald green
        elif composite_authenticity >= 55.0:
            verdict = "SUSPICIOUS / MANUAL REVIEW NEEDED"
            verdict_code = "SUSPICIOUS"
            badge_color = "#F59E0B"  # Amber
        else:
            verdict = "COUNTERFEIT / FAKE CURRENCY"
            verdict_code = "COUNTERFEIT"
            badge_color = "#EF4444"  # Coral red

        # Generate Annotated Image
        annotated_b64 = self.generate_annotated_image(
            img, thread_res, watermark_res, bleed_res, verdict, composite_authenticity, denom_spec
        )

        # NCI2TM 2014 Research Paper 5-Point Security Audit
        paper_audit = self.paper_detector.evaluate_paper_framework(img, denom_to_use)

        return {
            "verdict": verdict,
            "verdict_code": verdict_code,
            "badge_color": badge_color,
            "composite_authenticity_score": round(composite_authenticity, 1),
            "counterfeit_risk_score": round(100.0 - composite_authenticity, 1),
            "denomination": {
                "key": denom_to_use,
                "name": denom_spec["name"],
                "symbol": denom_spec["symbol"],
                "color_theme": denom_spec["base_color"],
                "identification_mark": denom_spec["identification_mark"],
                "confidence": denom_confidence
            },
            "security_checks": {
                "security_thread": thread_res,
                "watermark": watermark_res,
                "print_sharpness": sharpness_res,
                "bleed_lines": bleed_res,
                "aspect_ratio": aspect_res,
                "color_fidelity": {
                    "score": round(min(100.0, denom_confidence), 1),
                    "status": "PASS" if denom_confidence > 60 else "WARNING",
                    "details": f"Color matches {denom_spec['base_color']} palette profile."
                }
            },
            "wavelet_ml_analysis": {
                "features": wavelet_features,
                "ml_prediction": ml_prediction
            },
            "research_paper_audit": paper_audit,
            "annotated_image_base64": annotated_b64
        }

    def generate_annotated_image(self, img, thread_res, watermark_res, bleed_res, verdict, score, denom_spec):
        """
        Draws visual diagnostic annotations and status bounding boxes on the banknote.
        """
        annotated = img.copy()
        h, w = annotated.shape[:2]
        
        # Security Thread Box (Green if PASS, Red if FAIL, Yellow if WARNING)
        thread_box = thread_res.get("roi_box")
        if thread_box:
            tx, ty, tw, th = thread_box
            t_col = (0, 220, 0) if thread_res["status"] == "PASS" else ((0, 165, 255) if thread_res["status"] == "WARNING" else (0, 0, 240))
            cv2.rectangle(annotated, (tx, ty), (tx + tw, ty + th), t_col, 2)
            cv2.putText(annotated, f"Thread: {thread_res['status']}", (tx - 5, max(25, ty + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, t_col, 2)
            
        # Watermark Box
        wm_box = watermark_res.get("roi_box")
        if wm_box:
            wx, wy, ww, wh = wm_box
            w_col = (255, 200, 0) if watermark_res["status"] == "PASS" else (0, 0, 240)
            cv2.rectangle(annotated, (wx, wy), (wx + ww, wy + wh), w_col, 2)
            cv2.putText(annotated, f"Watermark: {watermark_res['status']}", (wx + 5, wy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, w_col, 2)
            
        # Bleed lines margin boxes
        b_col = (0, 220, 220) if bleed_res["status"] == "PASS" else (0, 0, 240)
        cv2.rectangle(annotated, (0, 0), (int(w * 0.08), h), b_col, 1)
        cv2.rectangle(annotated, (int(w * 0.92), 0), (w, h), b_col, 1)
        cv2.putText(annotated, "Bleed", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, b_col, 1)

        # Header banner overlay
        banner_h = 42
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (20, 24, 33), -1)
        cv2.addWeighted(overlay, 0.85, annotated, 0.15, 0, annotated)
        
        status_color = (0, 220, 100) if "GENUINE" in verdict else ((0, 180, 255) if "SUSPICIOUS" in verdict else (40, 40, 255))
        cv2.putText(annotated, f"{denom_spec['symbol']} | {verdict} ({score:.1f}%)", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)
        
        # Convert to base64 JPEG
        _, buffer = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        b64_str = base64.b64encode(buffer).decode('utf-8')
        return f"data:image/jpeg;base64,{b64_str}"
