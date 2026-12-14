"""
Flask Application Server for ML-based Counterfeit Currency Detection.
Serves interactive glassmorphic web dashboard, real-time image analysis API,
webcam inspection, and tabular ML playground.
"""

import os
import glob
import json
import base64
from dotenv import load_dotenv
load_dotenv()
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

from src.cv_engine import BanknoteCVEngine
from src.ml_engine import BanknoteMLEngine
from src.currency_spec import INR_DENOMINATIONS
from src.chatbot_engine import CurrencyChatbotEngine

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static', 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize engines
ml_engine = BanknoteMLEngine()
ml_engine.load_models()
cv_engine = BanknoteCVEngine(ml_engine=ml_engine)
chatbot_engine = CurrencyChatbotEngine()


def ensure_samples():
    """Ensure built-in specimen images exist even under WSGI/Gunicorn startup."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sentinel = os.path.join(base_dir, 'static', 'samples', 'sample_500_authentic.png')
    if not os.path.exists(sentinel):
        from src.sample_generator import generate_all_samples
        generate_all_samples()


ensure_samples()


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint for Docker / Hugging Face Spaces."""
    return jsonify({"status": "ok", "models_loaded": ml_engine.is_loaded}), 200


@app.route('/')
def index():
    """Main dashboard page."""
    agent_url = os.environ.get('STREAMLIT_AGENT_URL', 'http://localhost:8501')
    return render_template('index.html', agent_url=agent_url)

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

    # Append Indian Multi-Denomination Dataset Specimens (₹10, ₹20, ₹50, ₹100, ₹200, ₹500, ₹2000 from archive (1))
    all_denom_idx = os.path.join(base_dir, 'static', 'samples', 'all_denominations', 'curated_specimens.json')
    if os.path.exists(all_denom_idx):
        try:
            with open(all_denom_idx, 'r', encoding='utf-8') as f:
                all_samples = json.load(f)
                samples_data.extend(all_samples)
        except Exception as e:
            print(f"Note on loading all-denomination samples: {e}")

    # Append Indian Currency Dataset Specimens (REAL 500 & FAKE 500 from archive (2))
    indian_dataset_idx = os.path.join(base_dir, 'static', 'samples', 'indian_500_dataset', 'samples_index.json')
    if os.path.exists(indian_dataset_idx):
        try:
            with open(indian_dataset_idx, 'r') as f:
                indian_samples = json.load(f)
                samples_data.extend(indian_samples)
        except Exception as e:
            print(f"Note on loading Indian dataset samples: {e}")

    return jsonify({"status": "success", "samples": samples_data})

@app.route('/api/dataset/indian-500/metadata', methods=['GET'])
def get_indian_dataset_metadata():
    """Returns trained ML models metadata on the 801-sample Indian Currency Dataset."""
    meta_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'indian_currency_metadata.json')
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            return jsonify({"status": "success", "metadata": json.load(f)})
    return jsonify({"status": "error", "message": "Metadata not found"}), 404

@app.route('/api/verify/image', methods=['POST'])
def verify_image():
    """
    Analyzes an uploaded image, base64 payload, or sample image path.
    """
    try:
        specified_denom = request.form.get('denomination')
        if not specified_denom and request.is_json:
            json_body = request.get_json(silent=True) or {}
            specified_denom = json_body.get('denomination')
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

        # Persist last uploaded note for inspection
        if isinstance(file_source, bytes):
            try:
                base_dir = os.path.dirname(os.path.abspath(__file__))
                os.makedirs(os.path.join(base_dir, 'static', 'uploads'), exist_ok=True)
                with open(os.path.join(base_dir, 'static', 'uploads', 'last_uploaded_note.jpg'), 'wb') as f:
                    f.write(file_source)
            except Exception:
                pass
            
        # Execute Full Verification
        result = cv_engine.full_verification(file_source, specified_denomination=specified_denom)
        return jsonify({"status": "success", "data": result})
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/verify/batch', methods=['POST'])
def verify_batch():
    """
    High-throughput batch verification for bulk currency processing.
    Accepts multiple file uploads ('images') or list of sample filenames ('sample_filenames').
    Computes denomination face values, genuine vs counterfeit totals, and financial risk metrics.
    """
    try:
        results = []
        files = request.files.getlist('images')
        
        # 1. Check if multipart files are present
        if files and any(f.filename != '' for f in files):
            for file in files:
                if file.filename != '':
                    try:
                        content = file.read()
                        res = cv_engine.full_verification(content)
                        results.append({
                            "filename": file.filename,
                            "success": True,
                            "data": res
                        })
                    except Exception as err:
                        results.append({
                            "filename": file.filename,
                            "success": False,
                            "error": str(err)
                        })
        # 2. Check if JSON list of samples was passed
        elif request.is_json:
            json_body = request.get_json(silent=True) or {}
            sample_list = json_body.get('sample_filenames', [])
            base_dir = os.path.dirname(os.path.abspath(__file__))
            for raw_fname in sample_list:
                clean_fname = raw_fname.replace('\\', '/')
                parts = [secure_filename(p) for p in clean_fname.split('/') if p]
                sample_path = os.path.join(base_dir, 'static', 'samples', *parts)
                if os.path.exists(sample_path):
                    try:
                        res = cv_engine.full_verification(sample_path)
                        results.append({
                            "filename": raw_fname,
                            "success": True,
                            "data": res
                        })
                    except Exception as err:
                        results.append({
                            "filename": raw_fname,
                            "success": False,
                            "error": str(err)
                        })
                else:
                    results.append({
                        "filename": raw_fname,
                        "success": False,
                        "error": "File not found"
                    })
        else:
            return jsonify({"status": "error", "message": "No files or samples provided for batch verification."}), 400

        # Compute Batch Aggregation Metrics
        total_count = len(results)
        genuine_count = 0
        counterfeit_count = 0
        suspicious_count = 0
        genuine_val = 0
        counterfeit_val = 0

        for item in results:
            if item.get("success"):
                d = item["data"]
                denom_val = int(d["denomination"]["key"]) if d["denomination"]["key"].isdigit() else 0
                v_code = d.get("verdict_code", "")
                if v_code == "AUTHENTIC":
                    genuine_count += 1
                    genuine_val += denom_val
                elif v_code == "COUNTERFEIT":
                    counterfeit_count += 1
                    counterfeit_val += denom_val
                else:
                    suspicious_count += 1

        summary = {
            "total_notes": total_count,
            "genuine_count": genuine_count,
            "counterfeit_count": counterfeit_count,
            "suspicious_count": suspicious_count,
            "genuine_face_value": genuine_val,
            "counterfeit_loss_prevented": counterfeit_val,
            "authenticity_rate_pct": round((genuine_count / max(1, total_count)) * 100.0, 1)
        }

        return jsonify({
            "status": "success",
            "summary": summary,
            "results": results
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/report/export', methods=['POST'])
def export_report():
    """
    Generates a cryptographic forensic inspection report complete with
    SHA-256 fingerprint, RBI compliance matrix, and security certification stamp.
    """
    import hashlib
    import datetime
    try:
        data = request.get_json(force=True) if request.is_json else {}
        verification_data = data.get('verification_data', {})
        if not verification_data:
            return jsonify({"status": "error", "message": "No verification data provided."}), 400

        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
        payload_str = json.dumps(verification_data, sort_keys=True)
        sha256_hash = hashlib.sha256(payload_str.encode('utf-8')).hexdigest()

        dossier = {
            "certificate_id": f"CG-FORENSIC-{sha256_hash[:10].upper()}",
            "timestamp": timestamp,
            "sha256_fingerprint": sha256_hash,
            "issuing_authority": "CurrencyGuard AI Forensic Intelligence Lab",
            "regulatory_framework": "Reserve Bank of India (RBI) Mahatma Gandhi New Series & NCI2TM 2014 Standard",
            "denomination": verification_data.get("denomination", {}),
            "verdict": verification_data.get("verdict", "UNKNOWN"),
            "verdict_code": verification_data.get("verdict_code", "UNKNOWN"),
            "composite_authenticity_score": verification_data.get("composite_authenticity_score", 0),
            "counterfeit_risk_score": verification_data.get("counterfeit_risk_score", 100),
            "security_checks": verification_data.get("security_checks", {}),
            "research_paper_audit": verification_data.get("research_paper_audit", {}),
            "deep_neural_authenticity": verification_data.get("deep_neural_authenticity", {}),
            "wavelet_ml_analysis": verification_data.get("wavelet_ml_analysis", {})
        }

        return jsonify({"status": "success", "dossier": dossier})
    except Exception as e:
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

@app.route('/api/chat', methods=['POST'])
def chat():
    """
    CurrencyGuard AI Chatbot assistant endpoint.
    Accepts message, conversation history, and optional verification context.
    """
    try:
        data = request.get_json(force=True) if request.is_json else {}
        message = data.get('message', '').strip()
        context = data.get('context', {})
        history = data.get('history', [])
        lang = data.get('lang', 'auto')

        if not message:
            is_tamil = (lang == 'tamil')
            return jsonify({
                "status": "success",
                "data": {
                    "reply": chatbot_engine.get_welcome_message(is_tamil=is_tamil),
                    "suggested_prompts": chatbot_engine.get_suggested_prompts(is_tamil=is_tamil),
                    "badge": f"AI Assistant ({'தமிழ்' if is_tamil else 'EN'})"
                }
            })

        response = chatbot_engine.respond(message, context=context, history=history, lang=lang)
        return jsonify({
            "status": "success",
            "data": response
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/gemini/status', methods=['GET'])
def get_gemini_status():
    """Returns whether Gemini API key is configured and active model details."""
    try:
        from src.gemini_engine import get_gemini_engine
        engine = get_gemini_engine()
        return jsonify({
            "status": "success",
            "data": engine.get_status()
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/gemini/key', methods=['POST'])
def save_gemini_key():
    """Validates and saves a user-provided Gemini API key."""
    try:
        from src.gemini_engine import get_gemini_engine
        engine = get_gemini_engine()
        data = request.get_json(force=True) if request.is_json else {}
        key = data.get('api_key', '').strip()
        if not key:
            return jsonify({"status": "error", "message": "API key cannot be empty"}), 400

        result = engine.save_api_key(key)
        if result.get("success"):
            return jsonify({"status": "success", "data": result})
        else:
            return jsonify({"status": "error", "message": result.get("message", "Validation failed")}), 400
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/gemini/test', methods=['POST'])
def test_gemini_key():
    """Tests connection to Gemini API with optional key in request body."""
    try:
        from src.gemini_engine import get_gemini_engine
        engine = get_gemini_engine()
        data = request.get_json(force=True) if request.is_json else {}
        key = data.get('api_key', None)
        result = engine.test_connection(key)
        if result.get("success"):
            return jsonify({"status": "success", "data": result})
        else:
            return jsonify({"status": "error", "message": result.get("message")}), 400
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/rag/query', methods=['POST'])
def rag_query():
    """Direct Hybrid RAG Query endpoint with retrieved chunks & citations."""
    try:
        from src.rag_engine import get_rag_engine
        rag = get_rag_engine()
        data = request.get_json() or {}
        query = data.get('query', '')
        lang = data.get('lang', 'auto')
        top_k = int(data.get('top_k', 3))

        retrieved_chunks = rag.retrieve(query, top_k=top_k)
        generated_resp = rag.generate_grounded_response(query, lang=lang)

        return jsonify({
            "status": "success",
            "data": {
                "query": query,
                "retrieved_documents": retrieved_chunks,
                "grounded_response": generated_resp
            }
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/rag/corpus', methods=['GET'])
def get_rag_corpus():
    """Returns catalog of grounded knowledge corpus documents and statutes."""
    try:
        from src.rag_engine import RAG_KNOWLEDGE_DOCUMENTS
        docs_summary = [
            {
                "id": d["id"],
                "title": d["title"],
                "category": d["category"],
                "citations": d["citations"],
                "keywords": d["keywords"]
            }
            for d in RAG_KNOWLEDGE_DOCUMENTS
        ]
        return jsonify({
            "status": "success",
            "total_documents": len(docs_summary),
            "documents": docs_summary
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    ensure_samples()
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', 'false').lower() == 'true'
    print(f"Starting Flask Currency Detection Server on http://0.0.0.0:{port} ...")
    app.run(host='0.0.0.0', port=port, debug=debug)
