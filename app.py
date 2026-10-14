"""
Flask Application Server for ML-based Counterfeit Currency Detection.
Serves interactive glassmorphic web dashboard, real-time image analysis API,
webcam inspection, and tabular ML playground.
"""

import os
import glob
import json
import base64
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

from src.cv_engine import BanknoteCVEngine
from src.ml_engine import BanknoteMLEngine
from src.currency_spec import INR_DENOMINATIONS

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static', 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize engines
ml_engine = BanknoteMLEngine()
ml_engine.load_models()
cv_engine = BanknoteCVEngine(ml_engine=ml_engine)

@app.route('/')
def index():
    """Main dashboard page."""
    return render_template('index.html')

@app.route('/api/currency/specs', methods=['GET'])
def get_currency_specs():
    """Returns RBI currency specifications."""
    return jsonify({
        "status": "success",
        "denominations": INR_DENOMINATIONS
    })

@app.route('/api/models/metadata', methods=['GET'])
def get_model_metadata():
    """Returns trained models metadata, confusion matrices, and ROC data."""
    if not ml_engine.is_loaded:
        ml_engine.load_models()
    return jsonify({
        "status": "success",
        "metadata": ml_engine.metadata
    })

@app.route('/api/samples', methods=['GET'])
def get_samples():
    """Returns list of pre-generated test banknote specimens."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sample_dir = os.path.join(base_dir, 'static', 'samples')
    
    samples_data = [
        {
            "id": "500_auth",
            "name": "₹500 Note - Authentic Specimen",
            "denomination": "500",
            "is_authentic": True,
            "filename": "sample_500_authentic.png",
            "url": "/static/samples/sample_500_authentic.png",
            "badge": "Genuine",
            "description": "Standard Stone Grey note with windowed green/blue security thread, Mahatma Gandhi watermark, and 5 bleed lines."
        },
        {
            "id": "500_fake_blur",
            "name": "₹500 Note - Counterfeit (Inkjet Blur)",
            "denomination": "500",
            "is_authentic": False,
            "filename": "sample_500_counterfeit_blur.png",
            "url": "/static/samples/sample_500_counterfeit_blur.png",
            "badge": "Counterfeit",
            "description": "Commercial inkjet copy with blurred linework, missing windowed metallic thread, and flat watermark window."
        },
        {
            "id": "500_fake_thread",
            "name": "₹500 Note - Counterfeit (Missing Thread)",
            "denomination": "500",
            "is_authentic": False,
            "filename": "sample_500_counterfeit_thread.png",
            "url": "/static/samples/sample_500_counterfeit_thread.png",
            "badge": "Counterfeit",
            "description": "Fake note lacking authentic segmented metallic thread and containing improper border lines."
        },
        {
            "id": "2000_auth",
            "name": "₹2000 Note - Authentic Specimen",
            "denomination": "2000",
            "is_authentic": True,
            "filename": "sample_2000_authentic.png",
            "url": "/static/samples/sample_2000_authentic.png",
            "badge": "Genuine",
            "description": "Magenta note with 7 bleed lines, windowed thread, and 2.51 aspect ratio."
        },
        {
            "id": "2000_fake",
            "name": "₹2000 Note - Counterfeit (Degraded)",
            "denomination": "2000",
            "is_authentic": False,
            "filename": "sample_2000_counterfeit.png",
            "url": "/static/samples/sample_2000_counterfeit.png",
            "badge": "Counterfeit",
            "description": "Photocopied reproduction with color flaws, blurry print quality, and missing bleed lines."
        },
        {
            "id": "200_auth",
            "name": "₹200 Note - Authentic Specimen",
            "denomination": "200",
            "is_authentic": True,
            "filename": "sample_200_authentic.png",
            "url": "/static/samples/sample_200_authentic.png",
            "badge": "Genuine",
            "description": "Bright Yellow note with 4 bleed lines and 2 circles, authentic intaglio sharpness."
        },
        {
            "id": "100_auth",
            "name": "₹100 Note - Authentic Specimen",
            "denomination": "100",
            "is_authentic": True,
            "filename": "sample_100_authentic.png",
            "url": "/static/samples/sample_100_authentic.png",
            "badge": "Genuine",
            "description": "Lavender note with 4 bleed lines and genuine security thread pattern."
        }
    ]

    # Append Real Camera Photos from user's dataset
    try:
        from import_real_samples import import_real_samples
        real_items = import_real_samples()
        samples_data.extend(real_items)
    except Exception as e:
        print(f"Note on loading real samples: {e}")

    return jsonify({"status": "success", "samples": samples_data})

@app.route('/api/verify/image', methods=['POST'])
def verify_image():
    """
    Analyzes an uploaded image, base64 payload, or sample image path.
    """
    try:
        specified_denom = request.form.get('denomination') or (request.json and request.json.get('denomination'))
        if specified_denom in ["auto", ""]:
            specified_denom = None
            
        file_source = None
        
        # 1. File Upload (Multipart Form)
        if 'image' in request.files:
            file = request.files['image']
            if file.filename != '':
                file_source = file.read()
                
        # 2. Base64 payload (Webcam or canvas JSON)
        elif request.is_json and 'image_base64' in request.json:
            b64_str = request.json['image_base64']
            if ',' in b64_str:
                b64_str = b64_str.split(',', 1)[1]
            file_source = base64.b64decode(b64_str)
            
        # 3. Sample filename path
        elif request.is_json and 'sample_filename' in request.json:
            raw_fname = request.json['sample_filename'].replace('\\', '/')
            parts = [secure_filename(p) for p in raw_fname.split('/') if p]
            sample_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static', 'samples', *parts)
            if os.path.exists(sample_path):
                file_source = sample_path
            else:
                return jsonify({"status": "error", "message": f"Sample not found: {raw_fname}"}), 404
                
        if file_source is None:
            return jsonify({"status": "error", "message": "No valid image provided."}), 400
            
        # Execute Full Verification
        result = cv_engine.full_verification(file_source, specified_denomination=specified_denom)
        return jsonify({"status": "success", "data": result})
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/predict/ml', methods=['POST'])
def predict_ml():
    """
    Evaluates manual continuous wavelet features through all 5 ML models.
    """
    try:
        data = request.get_json(force=True)
        variance = float(data.get('variance', 0.0))
        skewness = float(data.get('skewness', 0.0))
        kurtosis = float(data.get('kurtosis', 0.0))
        entropy = float(data.get('entropy', 0.0))
        
        result = ml_engine.predict([variance, skewness, kurtosis, entropy])
        return jsonify({"status": "success", "data": result})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/paper/info', methods=['GET'])
def paper_info():
    """
    Returns research paper metadata and methodology according to
    SIMCA & FCRIT publication (NCI2TM: 2014, ISBN: 978-81-927230-0-6).
    """
    return jsonify({
        "status": "success",
        "paper": {
            "title": "Design of Counterfeit: Currency Detector",
            "citation": "NCI2TM: 2014, ISBN: 978-81-927230-0-6 (SIMCA / FCRIT)",
            "authors": [
                {"name": "Rupali Deshmane", "email": "rupali1014@gmail.com"},
                {"name": "Akash Gattani", "email": "ga2onrocks@gmail.com"},
                {"name": "Prajyoti Kadam", "email": "prajyotikadam93@gmail.com"},
                {"name": "Pranali Shirude", "email": "pranalishirude11@gmail.com"},
                {"name": "Anand Pardeshi", "email": "anandpardeshi23@gmail.com", "affiliation": "Dept. of IT, FCRIT, Vashi, Mumbai"}
            ],
            "institution": "Sinhgad Institute of Management and Computer Application (SIMCA) & FCRIT, Mumbai",
            "techniques": [
                {
                    "name": "Watermark Detection",
                    "section": "IV.B.(a)",
                    "description": "Mahatma Gandhi portrait light and shade tonal gradient + SIFT/ORB interest point Euclidean distance ratio matching (d1/d2)."
                },
                {
                    "name": "Security Thread Detection",
                    "section": "IV.B.(b)",
                    "description": "Readable windowed pattern with 'Bharat' (Hindi) & 'RBI' inscriptions, verifying continuous line alignment under transmitted light."
                },
                {
                    "name": "Currency Number Series",
                    "section": "IV.B.(c)",
                    "description": "9-character alphanumeric structure: 3-character prefix (1 numeral + 2 letters) + 6 serial digits (000001 to 1000000) with ascending font sizes."
                },
                {
                    "name": "Identification Mark Detection",
                    "section": "IV.B.(d)",
                    "description": "Tactile shape geometry for visually impaired: Circle (₹500), Diamond/Rectangle (₹1000/₹2000), Triangle (₹100), Square (₹50), Vertical Rectangle (₹20)."
                },
                {
                    "name": "See-Through Register",
                    "section": "IV.B.(e)",
                    "description": "Floral design printed on obverse and reverse vertical band next to watermark window, with back-to-back registration showing complete numeral."
                }
            ]
        }
    })

if __name__ == '__main__':
    # Ensure samples are created
    from src.sample_generator import generate_all_samples
    generate_all_samples()
    print("Starting Flask Currency Detection Server on http://127.0.0.1:5000 ...")
    app.run(host='0.0.0.0', port=5000, debug=True)
