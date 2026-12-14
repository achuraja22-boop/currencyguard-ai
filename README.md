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
You can run either the Flask Cyber Forensic Dashboard or the Streamlit Multi-Agent Forensic Assistant, or use the interactive batch runner:

```bash
# Option A: Quickstart via Batch Runner (Interactive Menu)
Run_Offline.bat

# Option B: Run Flask Cyber Forensic Dashboard (Port 5000)
python flask_app.py
# -> Navigate to: http://127.0.0.1:5000

# Option C: Run Streamlit Multi-Agent Forensic Agent (Port 8501)
streamlit run app.py
# -> Navigate to: http://localhost:8501
```

### 4. Run the Automated Test Suite (18 Advanced Tests)
```bash
python test_app.py
```

### 4. Advanced Multi-Spectral Forensic Laboratory
- **365nm Ultraviolet (UV-A) Darkfield Luminescence**: Simulates UV darkfield illumination to detect Optical Brightening Agents (OBAs). Genuine 100% cotton rag currency paper has zero OBAs and appears non-fluorescent/dull, while phosphorescent security fibers and thread dashes glow brightly; counterfeit commercial copy paper fluoresces with a violent bluish-white glare.
- **Transmitted Backlight (Infrared Penetration)**: Simulates high-candela backlighting to evaluate internal paper pulp thickness variation (Mahatma Gandhi tonal watermark, electrotype denomination numbers, and see-through register back-to-back floral alignment).
- **3D Intaglio Tactile Relief Reconstruction**: Reconstructs 3D surface normal topography $\vec{N}$ using directional gradients under oblique lighting, visualizing physical plate relief on numerals, bleed lines, and emblems vs flat 2D inkjet copies.
- **2D Fast Fourier Transform (FFT) Halftone Screen Analysis**: Computes 2D Fourier spatial frequency power spectra to detect periodic CMYK halftone screening angles (15°, 45°, 75°) characteristic of laser/inkjet printers vs continuous engraved intaglio plates.
- **Explainable AI (XAI) Forensic Saliency Heatmap**: Grad-CAM thermal attention map (TURBO colormap) spatially highlighting specific anomaly regions (red/hot) vs authentic consensus regions (blue/cool).
- **Ascending Serial Font Progression Analyzer**: Validates RBI Section IV.B.(c) specification where serial numerals monotonically ascend in height from left to right in mechanical numbering boxes ($r \ge 0.85$).
- **Split-Screen A/B Reference Comparator**: Interactive sliding divider comparing the inspected banknote directly against the official RBI master specimen for that denomination.

### 5. High-Throughput Batch Scanner & Financial Vault Audit
- **Parallel Bulk Inspection**: Upload dozens of notes simultaneously or test mixed currency bundles.
- **Financial Risk Metrics**: Computes Total Scanned Face Value, Genuine Face Value, Counterfeits Intercepted, and Total Financial Fraud Prevented in Indian Rupees (₹).
- **Interactive Batch Ledger**: Live audit table with thumbnail previews, individual feature status badges, composite authenticity scores, and 1-click deep forensic inspection.
- **Cryptographic Forensic Dossier Certification**: Issues official inspection certificates stamped with an immutable SHA-256 digital fingerprint, RBI regulatory framework citations, and exportable CSV/PDF audit logs.

---

## 📂 Project Architecture

```
d:/ml based currency detection/
├── app.py                          # Flask Web Application & REST API
├── train_models.py                 # Standalone ML training script
├── test_app.py                     # Automated integration test suite (15 test cases)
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
│   ├── deep_denomination_classifier.pkl
│   ├── deep_authenticity_classifier.pkl
│   └── model_metadata.json         # Metrics, confusion matrices & feature importances
├── src/
│   ├── __init__.py
│   ├── currency_spec.py            # RBI physical dimensions, colors & tolerances
│   ├── cv_engine.py                # Computer vision security feature analyzers
│   ├── forensic_spectral_engine.py # Multi-spectral, FFT, XAI & serial font analyzer
│   ├── research_paper_engine.py    # SIMCA/FCRIT NCI2TM 2014 5-point audit
│   ├── chatbot_engine.py           # Bilingual conversational AI assistant
│   ├── ml_engine.py                # Model training, inference & ensemble voting
│   ├── wavelet_extractor.py        # 2D DWT feature extraction from images
│   └── sample_generator.py         # Test specimen banknote generator
├── static/
│   ├── css/
│   │   ├── style.css               # Base layout & components
│   │   ├── theme.css               # Prestige dark obsidian & 24K gold theme
│   │   └── chatbot.css             # RupeeBot assistant styling
│   ├── js/
│   │   └── app.js                  # Frontend controller, batch scanner & audio manager
│   └── samples/                    # Banknote test specimen images (₹10 - ₹2000)
└── templates/
    └── index.html                  # Main responsive web dashboard & batch studio
```

---

## 🚀 Quickstart Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Automated Test Suite (15 Test Cases)
```bash
python test_app.py
```

### 3. Run the Web Dashboard
```bash
python app.py
```
Open your browser and navigate to: **[http://127.0.0.1:5000](http://127.0.0.1:5000)**

---

## 🔬 REST API Reference

| Endpoint | Method | Payload / Params | Description |
|---|---|---|---|
| `/` | `GET` | None | Web Dashboard UI |
| `/api/samples` | `GET` | None | Returns list of pre-generated test banknote specimens |
| `/api/verify/image` | `POST` | Multipart `image` OR JSON `{sample_filename}` OR `{image_base64}` | Full forensic verification returning diagnostic overlay, multi-spectral images, and XAI heatmap |
| `/api/verify/batch` | `POST` | Multipart `images` OR JSON `{sample_filenames}` | High-throughput batch processing with financial summary and tally metrics |
| `/api/report/export` | `POST` | JSON `{verification_data}` | Issues cryptographic forensic audit certificate with SHA-256 fingerprint |
| `/api/predict/ml` | `POST` | JSON `{variance, skewness, kurtosis, entropy}` | Returns real-time predictions from all 5 ML models |
| `/api/models/metadata` | `GET` | None | Returns benchmark metrics, accuracy scores, and feature importances |
| `/api/currency/specs` | `GET` | None | Returns official RBI currency specifications |
| `/api/paper/info` | `GET` | None | Returns NCI2TM 2014 research methodology citations |
| `/api/chat` | `POST` | JSON `{message, context, history}` | Interactive bilingual (English/Tamil) RupeeBot AI assistant |

---

## 📜 Academic Citations & Regulatory References
- **SIMCA & FCRIT Research Standard**: NCI2TM: 2014, ISBN: 978-81-927230-0-6
- **Reserve Bank of India (RBI)**: Mahatma Gandhi (New) Series Security Guidelines (₹10, ₹20, ₹50, ₹100, ₹200, ₹500, ₹2000)
- **UCI Machine Learning Repository**: Banknote Authentication Continuous Wavelet Evaluation

