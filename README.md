# CurrencyGuard AI — ML-Based Counterfeit Currency Detection System

An enterprise-grade, hybrid **Machine Learning & Computer Vision** system designed to detect counterfeit banknotes. The system specializes in **Indian Rupee (INR) Mahatma Gandhi (New) Series** banknotes (₹500, ₹2000, ₹200, ₹100) according to official Reserve Bank of India (RBI) physical security specifications, and integrates 5 trained ML models evaluated on the **UCI Banknote Authentication benchmark**.

---

## 🌟 Key Capabilities & Features

### 1. Computer Vision Forensic Inspector (RBI Security Standards)
- **Denomination & Color Spectrum Matching**: Detects Stone Grey (₹500), Magenta (₹2000), Bright Yellow (₹200), and Lavender (₹100) using HSV color histogram matching.
- **Windowed Metallic Security Thread Verification**: Inspects segmented windowed dash continuity, green-to-blue color shift, and magnetic profile variance.
- **Mahatma Gandhi Watermark Analysis**: Evaluates continuous tonal luminance gradation vs flat opaque paper (photocopier fake) or high-contrast prints.
- **Intaglio Sharpness & Blur Detection**: Laplacian variance ($\sigma^2(\nabla^2 I)$) detects low-DPI inkjet dithering and reproduction blur.
- **Tactile Bleed Lines Verification**: Verifies presence of angular diagonal intaglio bleed lines on borders (5 lines for ₹500, 7 for ₹2000, 4 for ₹200/₹100).
- **Geometric Aspect Ratio Calculation**: Verifies length-to-width dimensional proportions against RBI physical specs.
- **Annotated Visual Overlay**: Generates an interactive visual diagnostic image with colored bounding boxes (Green = Passed, Red = Failed, Amber = Warning).

### 2. Deep Learning Currency Denomination Classifier (MobileNetV3)
- **Trained on User Dataset**: `C:\Users\ashwi\Downloads\archive\Datasets` containing real smartphone photographs of Indian currency.
- **11-Class Recognition**: Automatically identifies `five_hundred` (₹500), `two_thousand` (₹2000), `two_hundred` (₹200), `hundred_new` / `hundred_old` (₹100), `fifty_new` / `fifty_old` (₹50), `twenty_new` / `twenty_old` (₹20), and `ten_new` / `ten_old` (₹10).
- **Auto-Orientation & Alignment**: Automatically detects smartphone camera rotation (vertical vs horizontal) and normalizes before forensic inspection.
- **Accuracy**: 83.77% across 11 multi-class real-world categories with sub-second inference.

### 3. Tabular ML Banknote Authentication Engine (UCI Benchmark)
Trains and ensembles 5 state-of-the-art classification architectures on continuous wavelet features (Wavelet Variance, Skewness, Kurtosis, and Shannon Image Entropy):
- **XGBoost Classifier**: 100.0% Test Accuracy, 100.0% ROC-AUC
- **Random Forest Classifier**: 99.42% Test Accuracy, 99.99% ROC-AUC
- **Support Vector Machine (RBF Kernel)**: 100.0% Test Accuracy, 100.0% ROC-AUC
- **Logistic Regression**: 97.38% Test Accuracy, 99.98% ROC-AUC
- **Multi-Layer Perceptron (Neural Net)**: 97.38% Test Accuracy, 100.0% ROC-AUC

### 3. Modern Interactive Web Application (Flask + Glassmorphic UI)
- **Instant 1-Click Banknote Specimens**: Pre-loaded with genuine and counterfeit test notes for ₹500, ₹2000, ₹200, and ₹100.
- **Drag-and-Drop & Webcam Scanner**: Upload any photo from your local disk or snap a photo directly from your webcam.
- **Interactive Wavelet Simulator**: Real-time sliders with instant synchronous predictions across all 5 models.
- **Benchmark & Analytics Dashboard**: Model comparison tables, confusion matrices, and feature importance rankings.
- **RBI Security Standards Reference**: Visual guide to official RBI security elements.

---

## 📂 Project Architecture

```
d:/ml based currency detection/
├── app.py                          # Flask Web Application & REST API
├── train_models.py                 # Standalone ML training script
├── test_app.py                     # Automated integration test suite
├── requirements.txt                # Python package dependencies
├── data/
│   ├── uci_banknote_authentication.csv
│   └── samples/                    # Generated authentic & counterfeit samples
├── models/
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   ├── svm.pkl
│   ├── logistic_regression.pkl
│   ├── mlp_neural_network.pkl
│   ├── scaler.pkl
│   └── model_metadata.json         # Metrics, confusion matrices & feature importances
├── src/
│   ├── __init__.py
│   ├── currency_spec.py            # RBI physical dimensions, colors & tolerances
│   ├── cv_engine.py                # Computer vision security feature analyzers
│   ├── ml_engine.py                # Model training, inference & ensemble voting
│   ├── wavelet_extractor.py        # 2D DWT feature extraction from images
│   └── sample_generator.py         # Test specimen banknote generator
├── static/
│   ├── css/
│   │   └── style.css               # Modern glassmorphism dark theme
│   ├── js/
│   │   └── app.js                  # Frontend controller & webcam logic
│   └── samples/                    # Banknote test specimen images
└── templates/
    └── index.html                  # Main responsive web dashboard
```

---

## 🚀 Quickstart Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Re-train Models
```bash
python train_models.py
```

### 3. Run the Web Dashboard
```bash
python app.py
```
Open your browser and navigate to: **[http://127.0.0.1:5000](http://127.0.0.1:5000)**

### 4. Run the Automated Test Suite
```bash
python test_app.py
```

---

## 🔬 REST API Reference

| Endpoint | Method | Payload / Params | Description |
|---|---|---|---|
| `/` | `GET` | None | Web Dashboard UI |
| `/api/samples` | `GET` | None | Returns list of pre-generated test banknote specimens |
| `/api/verify/image` | `POST` | Multipart `image` OR JSON `{sample_filename}` OR `{image_base64}` | Runs full CV & ML security verification and returns annotated overlay |
| `/api/predict/ml` | `POST` | JSON `{variance, skewness, kurtosis, entropy}` | Returns real-time predictions from all 5 ML models |
| `/api/models/metadata` | `GET` | None | Returns benchmark metrics, accuracy scores, and feature importances |
| `/api/currency/specs` | `GET` | None | Returns official RBI currency specifications |

---

## 📜 License
Developed for educational, research, and counterfeit detection validation purposes.
