"""
High-Fidelity Banknote Test Specimen Generator.
Creates authentic and counterfeit test banknote images according to RBI specifications
for demonstration, testing, and validation.
"""

import os
import cv2
import numpy as np
from src.currency_spec import INR_DENOMINATIONS

def draw_guilloche_pattern(canvas, x1, y1, x2, y2, color, step=12):
    """Draws intricate guilloche geometric lines simulating security intaglio printing."""
    for i in range(x1, x2, step):
        cv2.line(canvas, (i, y1), (i + 20, y2), color, 1, cv2.LINE_AA)
        cv2.line(canvas, (i + 20, y1), (i, y2), color, 1, cv2.LINE_AA)

def generate_specimen(denomination="500", is_authentic=True, counterfeit_flaw="blur"):
    """
    Generates a realistic test specimen banknote image.
    
    Args:
        denomination: '500', '2000', '200', or '100'
        is_authentic: boolean (True = Genuine note, False = Counterfeit)
        counterfeit_flaw: 'blur', 'missing_thread', 'wrong_bleed', or 'flat_watermark'
    """
    spec = INR_DENOMINATIONS[denomination]
    
    # Target resolution: width 900 px, height according to exact aspect ratio
    w = 900
    h = int(w / spec["aspect_ratio"])
    
    # Base banknote color
    r, g, b = spec["rgb_target"]
    bgr_base = np.array([b, g, r], dtype=np.uint8)
    
    # If counterfeit color flaw, shift color hue significantly
    if not is_authentic and counterfeit_flaw == "color_shift":
        bgr_base = np.array([int(b * 0.7), int(min(255, g * 1.3)), int(r * 0.6)], dtype=np.uint8)
        
    canvas = np.full((h, w, 3), bgr_base, dtype=np.uint8)
    
    # Add subtle background texture and guilloche patterns
    border_margin = 15
    cv2.rectangle(canvas, (border_margin, border_margin), (w - border_margin, h - border_margin), 
                  (int(b * 0.85), int(g * 0.85), int(r * 0.85)), 2)
    cv2.rectangle(canvas, (border_margin + 6, border_margin + 6), (w - border_margin - 6, h - border_margin - 6), 
                  (int(b * 0.9), int(g * 0.9), int(r * 0.9)), 1)
                  
    # Guilloche background pattern for authentic notes
    if is_authentic:
        draw_guilloche_pattern(canvas, 30, 30, w - 30, h - 30, 
                               (int(b * 0.92), int(g * 0.92), int(r * 0.92)), step=14)

    # 1. Bank Header: RESERVE BANK OF INDIA / भारतीय रिज़र्व बैंक
    header_color = (20, 24, 28)
    cv2.putText(canvas, "RESERVE BANK OF INDIA", (int(w * 0.22), 48), 
                cv2.FONT_HERSHEY_DUPLEX, 0.75, header_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, "GUARANTEED BY THE CENTRAL GOVERNMENT", (int(w * 0.22), 70), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (50, 50, 50), 1, cv2.LINE_AA)

    # 2. Denomination Numerals (Central & Corners)
    cv2.putText(canvas, spec["symbol"], (int(w * 0.22), int(h * 0.55)), 
                cv2.FONT_HERSHEY_TRIPLEX, 1.4, (25, 30, 35), 2, cv2.LINE_AA)
    cv2.putText(canvas, spec["devanagari"], (int(w * 0.22), int(h * 0.72)), 
                cv2.FONT_HERSHEY_COMPLEX, 1.0, (30, 35, 40), 2, cv2.LINE_AA)
    cv2.putText(canvas, spec["symbol"], (w - 140, 55), 
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (25, 30, 35), 2, cv2.LINE_AA)
    cv2.putText(canvas, spec["symbol"], (35, h - 35), 
                cv2.FONT_HERSHEY_DUPLEX, 0.7, (25, 30, 35), 2, cv2.LINE_AA)

    # 3. Security Thread
    tx_start = int(w * spec["security_thread"]["relative_x_start"])
    tx_end = int(w * spec["security_thread"]["relative_x_end"])
    t_width = tx_end - tx_start
    
    if is_authentic:
        # Windowed metallic thread: green-blue metallic segments with dashes
        dash_len = 28
        gap_len = 16
        y_curr = 20
        while y_curr < h - 20:
            # Metallic green-blue dash
            cv2.rectangle(canvas, (tx_start, y_curr), (tx_start + t_width, min(h - 20, y_curr + dash_len)), 
                          (70, 180, 50), -1)
            # Center micro-line inside dash
            cv2.line(canvas, (tx_start + t_width // 2, y_curr), 
                     (tx_start + t_width // 2, min(h - 20, y_curr + dash_len)), (220, 255, 120), 1)
            y_curr += (dash_len + gap_len)
    elif counterfeit_flaw == "missing_thread":
        # Missing thread or plain flat solid black line
        cv2.line(canvas, (tx_start + 4, 20), (tx_start + 4, h - 20), (40, 40, 40), 1)
    else:
        # Dull unsegmented brown-grey stripe
        cv2.rectangle(canvas, (tx_start, 20), (tx_start + t_width, h - 20), (80, 80, 80), -1)

    # 4. Mahatma Gandhi Watermark Region
    wm_cfg = spec["watermark_roi"]
    wx1 = int(w * wm_cfg["x_start"])
    wx2 = int(w * wm_cfg["x_end"])
    wy1 = int(h * wm_cfg["y_start"])
    wy2 = int(h * wm_cfg["y_end"])
    
    if is_authentic:
        # Create subtle tonal portrait gradation
        wm_center = ((wx1 + wx2) // 2, (wy1 + wy2) // 2)
        # Soft concentric gradient simulating pulp watermark
        for rad in range(75, 10, -5):
            intensity_offset = int((80 - rad) * 0.45)
            c_val = (
                min(255, int(b * 0.95) + intensity_offset),
                min(255, int(g * 0.95) + intensity_offset),
                min(255, int(r * 0.95) + intensity_offset)
            )
            cv2.ellipse(canvas, wm_center, (int(rad * 0.65), rad), 0, 0, 360, c_val, -1)
        # Electrotype numeral watermark in the window
        cv2.putText(canvas, spec["symbol"].replace("₹", ""), (wm_center[0] - 25, wm_center[1] + 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (int(b * 0.98 + 15), int(g * 0.98 + 15), int(r * 0.98 + 15)), 2, cv2.LINE_AA)
    else:
        # Counterfeit flat paper or plain white cutout
        cv2.rectangle(canvas, (wx1 + 5, wy1 + 5), (wx2 - 5, wy2 - 5), 
                      (int(b * 0.98), int(g * 0.98), int(r * 0.98)), -1)

    # 5. Bleed Lines on Margins (Left & Right)
    bleed_count = spec["bleed_lines"]["count"]
    if is_authentic:
        line_spacing = (h - 100) // (bleed_count + 1)
        for i in range(1, bleed_count + 1):
            y_pos = 50 + (i * line_spacing)
            # Left bleed line: 45 degree angle
            cv2.line(canvas, (8, y_pos + 12), (32, y_pos - 12), (20, 20, 20), 3, cv2.LINE_AA)
            # Right bleed line
            cv2.line(canvas, (w - 32, y_pos - 12), (w - 8, y_pos + 12), (20, 20, 20), 3, cv2.LINE_AA)
    elif counterfeit_flaw == "wrong_bleed":
        # Missing or single straight line
        cv2.line(canvas, (10, 80), (10, h - 80), (70, 70, 70), 1)

    # 6. Identification Mark for visually impaired (Circle / Rectangle / H / Triangle)
    id_mark_x = w - 65
    id_mark_y = int(h * 0.5)
    id_col = (20, 20, 20)
    if denomination == "500":
        cv2.circle(canvas, (id_mark_x, id_mark_y), 18, id_col, 2, cv2.LINE_AA)
        cv2.putText(canvas, "500", (id_mark_x - 12, id_mark_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, id_col, 1)
    elif denomination == "2000":
        cv2.rectangle(canvas, (id_mark_x - 14, id_mark_y - 20), (id_mark_x + 14, id_mark_y + 20), id_col, 2)
    elif denomination == "200":
        cv2.putText(canvas, "H", (id_mark_x - 10, id_mark_y + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0, id_col, 2)
    elif denomination == "100":
        pts = np.array([[id_mark_x, id_mark_y - 18], [id_mark_x - 16, id_mark_y + 16], [id_mark_x + 16, id_mark_y + 16]])
        cv2.polylines(canvas, [pts], True, id_col, 2)

    # 7. Quality Processing (Crisp intaglio for authentic, Gaussian blur & halftone noise for counterfeit)
    if not is_authentic:
        if counterfeit_flaw == "blur" or True:
            # Simulates consumer-grade inkjet / laser printing softness
            canvas = cv2.GaussianBlur(canvas, (9, 9), 3.5)
            # Add mild noise
            noise = np.random.normal(0, 7, canvas.shape).astype(np.int16)
            canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    else:
        # Add high-frequency intaglio edge details
        sharp_kernel = np.array([[0, -0.2, 0], [-0.2, 1.8, -0.2], [0, -0.2, 0]])
        canvas = cv2.filter2D(canvas, -1, sharp_kernel)

    return canvas

def generate_all_samples():
    """Generates a complete suite of test specimens into static and data folders."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target_dirs = [
        os.path.join(base_dir, 'data', 'samples'),
        os.path.join(base_dir, 'static', 'samples')
    ]
    for d in target_dirs:
        os.makedirs(d, exist_ok=True)
        
    specimens = [
        ("sample_500_authentic.png", "500", True, None, "Authentic ₹500 Note Specimen"),
        ("sample_500_counterfeit_blur.png", "500", False, "blur", "Counterfeit ₹500 (Inkjet Blur & No Thread)"),
        ("sample_500_counterfeit_thread.png", "500", False, "missing_thread", "Counterfeit ₹500 (Missing Security Thread)"),
        ("sample_2000_authentic.png", "2000", True, None, "Authentic ₹2000 Note Specimen"),
        ("sample_2000_counterfeit.png", "2000", False, "blur", "Counterfeit ₹2000 (Low Res & Wrong Bleed)"),
        ("sample_200_authentic.png", "200", True, None, "Authentic ₹200 Note Specimen"),
        ("sample_100_authentic.png", "100", True, None, "Authentic ₹100 Note Specimen"),
    ]
    
    generated_info = []
    
    for filename, denom, is_auth, flaw, desc in specimens:
        img = generate_specimen(denomination=denom, is_authentic=is_auth, counterfeit_flaw=flaw)
        for d in target_dirs:
            save_path = os.path.join(d, filename)
            cv2.imwrite(save_path, img)
            
        generated_info.append({
            "filename": filename,
            "denomination": denom,
            "is_authentic": is_auth,
            "flaw": flaw,
            "description": desc,
            "url": f"/static/samples/{filename}"
        })
        
    print(f"Generated {len(generated_info)} test banknote specimens in static/samples and data/samples.")
    return generated_info

if __name__ == "__main__":
    generate_all_samples()
