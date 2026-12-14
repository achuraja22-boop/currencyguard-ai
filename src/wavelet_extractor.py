"""
Wavelet Feature Extractor for Banknote Authentication.
Extracts continuous Wavelet Transform statistics (Variance, Skewness, Kurtosis)
and Shannon Image Entropy from banknote images, matching the UCI benchmark formulation.
"""

import numpy as np
import cv2
import pywt
from scipy import stats

class WaveletFeatureExtractor:
    """
    Extracts 4 continuous features from an input image:
    1. Variance of Wavelet Transformed image
    2. Skewness of Wavelet Transformed image
    3. Kurtosis of Wavelet Transformed image
    4. Shannon Entropy of the image
    """
    
    def __init__(self, wavelet='haar', target_size=(400, 400)):
        self.wavelet = wavelet
        self.target_size = target_size

    def extract(self, image):
        """
        Extract wavelet features from an image.
        
        Args:
            image: numpy array (BGR, RGB or Grayscale)
            
        Returns:
            dict containing:
                - variance (float)
                - skewness (float)
                - kurtosis (float)
                - entropy (float)
                - raw_features (list of 4 floats)
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
            
        # Standardize size to match standard reference resolution
        if gray.shape != self.target_size:
            gray_resized = cv2.resize(gray, self.target_size, interpolation=cv2.INTER_AREA)
        else:
            gray_resized = gray

        # Perform 2D Discrete Wavelet Transform
        coeffs = pywt.dwt2(gray_resized, self.wavelet)
        cA, (cH, cV, cD) = coeffs

        # Concatenate detailed sub-bands (Horizontal, Vertical, Diagonal)
        details = np.concatenate([cH.flatten(), cV.flatten(), cD.flatten()])

        # Calculate higher-order statistical moments with NaN/Inf protection
        raw_variance = float(np.var(details))
        raw_skewness = float(np.nan_to_num(stats.skew(details), nan=0.0, posinf=10.0, neginf=-10.0))
        raw_kurtosis = float(np.nan_to_num(stats.kurtosis(details), nan=0.0, posinf=20.0, neginf=-20.0))

        # Calculate Shannon entropy from normalized grayscale histogram
        hist, _ = np.histogram(gray_resized, bins=256, range=(0, 256), density=True)
        hist = hist[hist > 0]
        shannon_entropy = float(-np.sum(hist * np.log2(hist)))

        # UCI Normalization / Scaling alignment:
        # In the original UCI dataset, variance is normalized centered around ~0.43 (std ~2.84),
        # skewness centered ~1.92, kurtosis ~1.39, entropy ~ -1.19.
        # We provide both standardized calibrated features for the ML models and raw metrics.
        # Calibrated formula mapping:
        calibrated_var = (np.log1p(raw_variance) - 6.5) * 1.5
        calibrated_skew = raw_skewness * 2.5
        calibrated_kurt = raw_kurtosis * 0.8
        calibrated_entropy = shannon_entropy - 8.5

        return {
            "variance": float(round(calibrated_var, 4)),
            "skewness": float(round(calibrated_skew, 4)),
            "kurtosis": float(round(calibrated_kurt, 4)),
            "entropy": float(round(calibrated_entropy, 4)),
            "raw_variance": float(round(raw_variance, 4)),
            "raw_skewness": float(round(raw_skewness, 4)),
            "raw_kurtosis": float(round(raw_kurtosis, 4)),
            "shannon_entropy": float(round(shannon_entropy, 4)),
            "features_list": [
                float(calibrated_var),
                float(calibrated_skew),
                float(calibrated_kurt),
                float(calibrated_entropy)
            ]
        }
