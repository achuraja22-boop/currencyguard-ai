"""
Currency Specifications for Reserve Bank of India (RBI) Mahatma Gandhi (New) Series Banknotes.
Defines physical dimensions, aspect ratios, RGB/HSV color profiles, bleed lines, and security regions.
"""

# RBI Mahatma Gandhi New Series Denominations Specs
INR_DENOMINATIONS = {
    "500": {
        "name": "Indian Rupee ₹500",
        "symbol": "₹500",
        "devanagari": "५००",
        "base_color": "Stone Grey",
        # Approximate standard RGB range
        "rgb_target": (118, 128, 122),
        # HSV range for stone grey (Low-to-moderate saturation, mid-range brightness)
        "hsv_range": {
            "h_min": 35, "h_max": 105,
            "s_min": 10, "s_max": 90,
            "v_min": 70, "v_max": 200
        },
        "dimensions_mm": {"width": 150, "height": 66},
        "aspect_ratio": 150.0 / 66.0,  # ~2.2727
        "bleed_lines": {
            "count": 5,
            "pattern": "5 angular bleed lines (left and right edges)",
            "layout": "2 lines top, 3 lines bottom"
        },
        "identification_mark": "Circle with ₹500 on right",
        "security_thread": {
            "relative_x_start": 0.38,
            "relative_x_end": 0.43,
            "type": "windowed_magnetic_color_shift",
            "normal_color": "green",
            "tilted_color": "blue"
        },
        "watermark_roi": {
            "x_start": 0.65, "x_end": 0.88,
            "y_start": 0.20, "y_end": 0.85
        },
        "min_sharpness_score": 120.0
    },
    "2000": {
        "name": "Indian Rupee ₹2000",
        "symbol": "₹2000",
        "devanagari": "२०००",
        "base_color": "Magenta",
        "rgb_target": (195, 60, 130),
        "hsv_range": {
            "h_min": 140, "h_max": 175,
            "s_min": 70, "s_max": 255,
            "v_min": 90, "v_max": 255
        },
        "dimensions_mm": {"width": 166, "height": 66},
        "aspect_ratio": 166.0 / 66.0,  # ~2.5151
        "bleed_lines": {
            "count": 7,
            "pattern": "7 angular bleed lines (left and right edges)",
            "layout": "1-2-1-2-1 layout"
        },
        "identification_mark": "Rectangle on right side",
        "security_thread": {
            "relative_x_start": 0.38,
            "relative_x_end": 0.43,
            "type": "windowed_magnetic_color_shift",
            "normal_color": "green",
            "tilted_color": "blue"
        },
        "watermark_roi": {
            "x_start": 0.65, "x_end": 0.88,
            "y_start": 0.20, "y_end": 0.85
        },
        "min_sharpness_score": 120.0
    },
    "200": {
        "name": "Indian Rupee ₹200",
        "symbol": "₹200",
        "devanagari": "२००",
        "base_color": "Bright Yellow",
        "rgb_target": (230, 175, 55),
        "hsv_range": {
            "h_min": 15, "h_max": 38,
            "s_min": 90, "s_max": 255,
            "v_min": 120, "v_max": 255
        },
        "dimensions_mm": {"width": 146, "height": 66},
        "aspect_ratio": 146.0 / 66.0,  # ~2.2121
        "bleed_lines": {
            "count": 4,
            "pattern": "4 angular bleed lines with 2 circles between",
            "layout": "2-circle-2"
        },
        "identification_mark": "H symbol on right side",
        "security_thread": {
            "relative_x_start": 0.37,
            "relative_x_end": 0.42,
            "type": "windowed_magnetic_color_shift",
            "normal_color": "green",
            "tilted_color": "blue"
        },
        "watermark_roi": {
            "x_start": 0.65, "x_end": 0.88,
            "y_start": 0.20, "y_end": 0.85
        },
        "min_sharpness_score": 115.0
    },
    "100": {
        "name": "Indian Rupee ₹100",
        "symbol": "₹100",
        "devanagari": "१००",
        "base_color": "Lavender",
        "rgb_target": (160, 150, 190),
        "hsv_range": {
            "h_min": 115, "h_max": 145,
            "s_min": 25, "s_max": 140,
            "v_min": 100, "v_max": 230
        },
        "dimensions_mm": {"width": 142, "height": 66},
        "aspect_ratio": 142.0 / 66.0,  # ~2.1515
        "bleed_lines": {
            "count": 4,
            "pattern": "4 angular bleed lines (left and right edges)",
            "layout": "4 equal lines"
        },
        "identification_mark": "Triangle symbol on right side",
        "security_thread": {
            "relative_x_start": 0.37,
            "relative_x_end": 0.42,
            "type": "windowed_magnetic_color_shift",
            "normal_color": "green",
            "tilted_color": "blue"
        },
        "watermark_roi": {
            "x_start": 0.65, "x_end": 0.88,
            "y_start": 0.20, "y_end": 0.85
        },
        "min_sharpness_score": 115.0
    },
    "50": {
        "name": "Indian Rupee ₹50",
        "symbol": "₹50",
        "devanagari": "५०",
        "base_color": "Fluorescent Blue",
        "rgb_target": (90, 175, 215),
        "hsv_range": {
            "h_min": 90, "h_max": 120,
            "s_min": 60, "s_max": 220,
            "v_min": 110, "v_max": 255
        },
        "dimensions_mm": {"width": 135, "height": 66},
        "aspect_ratio": 135.0 / 66.0,  # ~2.045
        "bleed_lines": {"count": 0, "pattern": "No bleed lines (low denomination)", "layout": "none"},
        "identification_mark": "Micro-lettering RBI and 50",
        "security_thread": {
            "relative_x_start": 0.36, "relative_x_end": 0.41,
            "type": "windowed_magnetic", "normal_color": "green", "tilted_color": "blue"
        },
        "watermark_roi": {"x_start": 0.65, "x_end": 0.88, "y_start": 0.20, "y_end": 0.85},
        "min_sharpness_score": 110.0
    },
    "20": {
        "name": "Indian Rupee ₹20",
        "symbol": "₹20",
        "devanagari": "२०",
        "base_color": "Greenish Yellow",
        "rgb_target": (185, 195, 65),
        "hsv_range": {
            "h_min": 35, "h_max": 65,
            "s_min": 60, "s_max": 230,
            "v_min": 110, "v_max": 255
        },
        "dimensions_mm": {"width": 129, "height": 63},
        "aspect_ratio": 129.0 / 63.0,  # ~2.047
        "bleed_lines": {"count": 0, "pattern": "No bleed lines", "layout": "none"},
        "identification_mark": "Micro-lettering",
        "security_thread": {
            "relative_x_start": 0.36, "relative_x_end": 0.41,
            "type": "windowed_magnetic", "normal_color": "green", "tilted_color": "blue"
        },
        "watermark_roi": {"x_start": 0.65, "x_end": 0.88, "y_start": 0.20, "y_end": 0.85},
        "min_sharpness_score": 105.0
    },
    "10": {
        "name": "Indian Rupee ₹10",
        "symbol": "₹10",
        "devanagari": "१०",
        "base_color": "Chocolate Brown",
        "rgb_target": (150, 110, 85),
        "hsv_range": {
            "h_min": 10, "h_max": 28,
            "s_min": 50, "s_max": 180,
            "v_min": 60, "v_max": 180
        },
        "dimensions_mm": {"width": 123, "height": 63},
        "aspect_ratio": 123.0 / 63.0,  # ~1.952
        "bleed_lines": {"count": 0, "pattern": "No bleed lines", "layout": "none"},
        "identification_mark": "Micro-lettering",
        "security_thread": {
            "relative_x_start": 0.36, "relative_x_end": 0.41,
            "type": "windowed_magnetic", "normal_color": "green", "tilted_color": "blue"
        },
        "watermark_roi": {"x_start": 0.65, "x_end": 0.88, "y_start": 0.20, "y_end": 0.85},
        "min_sharpness_score": 100.0
    }
}

SECURITY_WEIGHTS = {
    "security_thread": 0.25,
    "watermark": 0.20,
    "print_sharpness": 0.20,
    "color_fidelity": 0.15,
    "bleed_lines": 0.10,
    "aspect_ratio": 0.10
}
