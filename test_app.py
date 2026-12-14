"""
Comprehensive Test Suite for CurrencyGuard AI Application.
Tests:
1. Home Page GET /
2. Banknote Specimens Repository GET /api/samples
3. Authentic INR 500 Banknote Verification POST /api/verify/image
4. Counterfeit INR 500 Banknote Verification POST /api/verify/image
5. Tabular Continuous Wavelet ML Prediction POST /api/predict/ml
6. Machine Learning Models Metadata GET /api/models/metadata
7. Reserve Bank of India Currency Specifications GET /api/currency/specs
8. SIMCA / FCRIT 2014 Research Paper Citation GET /api/paper/info
9. 5-Point Forensic Forensic Audit Consistency Verification
10. Multi-Denomination Indian Currency Metadata GET /api/dataset/indian-500/metadata
11. Multi-Denomination Counterfeit Detection (INR 100 specimen)
12. 100% Offline Self-Hosted Vendor Assets Verification (Fonts, Icons, Theme)
"""

import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

try:
    from flask_app import app
except ImportError:
    from app import app


def run_tests():
    client = app.test_client()

    print("1. Testing GET / (Home Page)...")
    r1 = client.get('/')
    assert r1.status_code == 200, f"Home failed: {r1.status_code}"
    print("   [OK] Home page loaded successfully.")

    print("2. Testing GET /api/samples...")
    r2 = client.get('/api/samples')
    assert r2.status_code == 200
    samples = r2.get_json()['samples']
    assert len(samples) >= 7, f"Expected at least 7 samples, got {len(samples)}"
    print(f"   [OK] Loaded {len(samples)} test banknote specimens across all denominations.")

    print("3. Testing POST /api/verify/image with Authentic INR 500...")
    r3 = client.post('/api/verify/image', json={'sample_filename': 'all_denominations/specimen_inr_500_real_1.jpg'})
    assert r3.status_code == 200
    data3 = r3.get_json()['data']
    print(f"   [OK] Result: {data3['verdict']} - Score: {data3['composite_authenticity_score']}%")
    assert 'GENUINE' in data3['verdict']

    print("4. Testing POST /api/verify/image with Counterfeit INR 500...")
    r4 = client.post('/api/verify/image', json={'sample_filename': 'all_denominations/specimen_inr_500_fake_1.jpg'})
    assert r4.status_code == 200
    data4 = r4.get_json()['data']
    print(f"   [OK] Result: {data4['verdict']} - Score: {data4['composite_authenticity_score']}%")
    assert 'COUNTERFEIT' in data4['verdict']

    print("5. Testing POST /api/predict/ml (Tabular ML Ensemble)...")
    r5 = client.post('/api/predict/ml', json={
        'variance': 3.62,
        'skewness': 8.66,
        'kurtosis': -2.8,
        'entropy': -0.45
    })
    assert r5.status_code == 200
    data5 = r5.get_json()['data']
    print(f"   [OK] Ensemble: {data5['ensemble_verdict']} - Score: {data5['overall_authenticity_score']}%")
    assert data5['ensemble_verdict'] == 'Authentic'

    print("6. Testing GET /api/models/metadata...")
    r6 = client.get('/api/models/metadata')
    assert r6.status_code == 200
    meta = r6.get_json()['metadata']
    print(f"   [OK] Metadata loaded for models: {list(meta['models'].keys())}")

    print("7. Testing GET /api/currency/specs...")
    r7 = client.get('/api/currency/specs')
    assert r7.status_code == 200
    specs = r7.get_json()['denominations']
    print(f"   [OK] Currency specs loaded for denominations: {list(specs.keys())}")

    print("8. Testing GET /api/paper/info (SIMCA / FCRIT 2014 Research Paper)...")
    r8 = client.get('/api/paper/info')
    assert r8.status_code == 200
    pdata = r8.get_json()['paper']
    assert 'Design of Counterfeit' in pdata['title']
    assert len(pdata['techniques']) == 5
    print(f"   [OK] Research Paper info verified: {pdata['citation']}")

    print("9. Verifying research_paper_audit output in image verification...")
    assert 'research_paper_audit' in data3
    assert 'techniques_breakdown' in data3['research_paper_audit']
    assert len(data3['research_paper_audit']['techniques_breakdown']) == 5
    print(f"   [OK] 5-Point Audit passed with verdict: {data3['research_paper_audit']['paper_verdict']}")

    print("10. Testing GET /api/dataset/indian-500/metadata (All 7 Denominations Dataset)...")
    r10 = client.get('/api/dataset/indian-500/metadata')
    assert r10.status_code == 200
    ind_meta = r10.get_json()['metadata']
    assert ind_meta['total_samples'] >= 790
    print(f"   [OK] Loaded Indian currency metadata for {ind_meta['total_samples']} banknotes across models: {list(ind_meta['models'].keys())}")

    print("11. Testing Multi-Denomination Counterfeit Detection (INR 100 Fake)...")
    r11 = client.post('/api/verify/image', json={'sample_filename': 'all_denominations/specimen_inr_100_fake_1.jpg'})
    assert r11.status_code == 200
    data11 = r11.get_json()['data']
    print(f"   [OK] INR 100 Counterfeit Detected: {data11['verdict']} - Score: {data11['composite_authenticity_score']}%")
    assert 'COUNTERFEIT' in data11['verdict']

    print("12. Testing 100% Offline Self-Hosted Vendor Assets...")
    offline_paths = [
        '/static/vendor/fonts/fonts.css',
        '/static/vendor/fontawesome/all.min.css',
        '/static/css/theme.css',
        '/static/vendor/fonts/font_3.woff2',
        '/static/vendor/fontawesome/webfonts/fa-solid-900.woff2',
        '/static/css/chatbot.css'
    ]
    for path in offline_paths:
        res = client.get(path)
        assert res.status_code == 200, f"Failed to serve offline asset: {path}"
        assert len(res.data) > 0
    print(f"   [OK] All {len(offline_paths)} local vendor assets verified offline with HTTP 200.")

    print("13. Testing POST /api/chat (CurrencyGuard AI Assistant)...")
    r13 = client.post('/api/chat', json={'message': '₹500 security features'})
    assert r13.status_code == 200
    data13 = r13.get_json()
    assert data13['status'] == 'success'
    assert 'reply' in data13['data']
    assert len(data13['data']['suggested_prompts']) > 0
    print("   [OK] AI Chatbot verified with dynamic response & suggested prompts.")

    # Tanglish test
    r13_ta = client.post('/api/chat', json={'message': 'na original note upload pana 70% harudhuu'})
    assert r13_ta.status_code == 200
    assert '70%' in r13_ta.get_json()['data']['reply']
    print("   [OK] AI Chatbot verified with Tamil / Tanglish contextual response.")

    print("14. Testing Multi-Spectral Laboratory Imaging & Serial Font Progression...")
    r14 = client.post('/api/verify/image', json={'sample_filename': 'all_denominations/specimen_inr_500_real_1.jpg'})
    assert r14.status_code == 200
    data14 = r14.get_json()['data']
    assert 'spectral_forensics' in data14, "Missing spectral_forensics in verification response"
    specs = data14['spectral_forensics']
    assert 'uv_luminescence_base64' in specs
    assert 'transmitted_backlight_base64' in specs
    assert 'intaglio_relief_base64' in specs
    assert 'fft_spectrum_base64' in specs
    assert 'xai_saliency_base64' in specs
    assert 'fft_metrics' in specs
    assert 'serial_font_progression' in data14['security_checks']
    print("   [OK] Multi-spectral laboratory views (UV, Backlight, Intaglio Relief, 2D FFT, XAI Heatmap) and Serial Progression verified.")

    print("15. Testing High-Throughput Batch Scanning & Cryptographic Dossier Export...")
    r15 = client.post('/api/verify/batch', json={
        'sample_filenames': [
            'all_denominations/specimen_inr_500_real_1.jpg',
            'all_denominations/specimen_inr_500_fake_1.jpg'
        ]
    })
    assert r15.status_code == 200
    batch_json = r15.get_json()
    assert batch_json['status'] == 'success'
    summary = batch_json['summary']
    assert summary['total_notes'] == 2
    assert summary['genuine_count'] == 1
    assert summary['counterfeit_count'] == 1
    assert summary['genuine_face_value'] == 500

    r15_dossier = client.post('/api/report/export', json={'verification_data': batch_json['results'][0]['data']})
    assert r15_dossier.status_code == 200
    dossier = r15_dossier.get_json()['dossier']
    assert 'certificate_id' in dossier
    assert 'sha256_fingerprint' in dossier
    assert len(dossier['sha256_fingerprint']) == 64
    print(f"   [OK] Batch verification & Cryptographic Dossier verified (Certificate: {dossier['certificate_id']}).")

    print("16. Testing Banknote Physical Dimension Prediction Engine & Tanglish AI Query...")
    # Verify dimensions payload on real note photo
    r16 = client.post('/api/verify/image', json={'sample_filename': 'all_denominations/specimen_inr_500_real_1.jpg'})
    assert r16.status_code == 200
    d16 = r16.get_json()['data']
    assert 'predicted_dimensions' in d16
    pdim = d16['predicted_dimensions']
    assert 'physical_dimensions' in pdim
    assert 'mm' in pdim['physical_dimensions']
    assert 'target_rbi_dimensions' in pdim
    assert 'rectified_aspect_ratio' in pdim
    assert 'closest_denomination_by_geometry' in pdim
    assert 'all_denomination_fits' in pdim
    assert len(pdim['all_denomination_fits']) == 7
    print(f"   [OK] Dimension Prediction Engine: Predicted {pdim['physical_dimensions']} (Target: {pdim['target_rbi_dimensions']}) - Closest: {pdim['closest_denomination_by_geometry']}.")

    # Test Tanglish dimension question in AI chatbot
    r16_chat = client.post('/api/chat', json={'message': 'nan kudukura notela yella dimension marri irruku so dimension preedict pannu'})
    assert r16_chat.status_code == 200
    chat_data = r16_chat.get_json()['data']
    assert 'Dimension & Geometry' in chat_data['badge']
    assert 'Dimension & Geometry' in chat_data['reply']
    print("   [OK] Tanglish dimension query successfully routed to Dimension & Geometry AI.")

    print("17. Testing Real-Time Everyday Use Cases in AI Chatbot (Shopkeeper, ATM, Torn notes, BNS protection)...")
    # Test 5-second shopkeeper test
    r17_shop = client.post('/api/chat', json={'message': '5 second shop counter test epdi pannanum'})
    assert r17_shop.status_code == 200
    shop_data = r17_shop.get_json()['data']
    assert '🏪 Retail Counter Guide' in shop_data['badge']
    assert 'Collar Scratch' in shop_data['reply']
    print("   [OK] 5-Second Shopkeeper Counter Test verified.")

    # Test ATM fake note incident
    r17_atm = client.post('/api/chat', json={'message': 'ATM la fake note vandhuduchu what to do'})
    assert r17_atm.status_code == 200
    atm_data = r17_atm.get_json()['data']
    assert '🏧 ATM Incident Helper' in atm_data['badge']
    assert 'CCTV' in atm_data['reply']
    print("   [OK] ATM Fake Note Incident Protocol verified.")

    # Test Torn note exchange rules
    r17_torn = client.post('/api/chat', json={'message': 'kizhinja note bank la exchange panni refund tharuvangala'})
    assert r17_torn.status_code == 200
    torn_data = r17_torn.get_json()['data']
    assert '💵 RBI Note Refund Rules' in torn_data['badge']
    assert '80%' in torn_data['reply']
    assert '100%' in torn_data['reply']
    print("   [OK] Torn / Soiled Note RBI Refund Rules verified.")

    # Test Police Arrest / BNS 2023 protection
    r17_law = client.post('/api/chat', json={'message': 'will police arrest me for fake note bns sattam'})
    assert r17_law.status_code == 200
    law_data = r17_law.get_json()['data']
    assert '⚖️ BNS 2023 Legal Shield' in law_data['badge']
    assert 'Section 179' in law_data['reply']
    print("   [OK] BNS 2023 Statutory Protection & Rights verified.")

    # Test Pen mark on note
    r17_pen = client.post('/api/chat', json={'message': 'notela pen ezhudhirukku selluma'})
    assert r17_pen.status_code == 200
    pen_data = r17_pen.get_json()['data']
    assert '🖊️ Pen & Writing Legal Tender' in pen_data['badge']
    assert 'LEGAL TENDER' in pen_data['reply']
    print("   [OK] Pen Mark & Scribbled Note Legal Tender rule verified.")

    # Test Interactive Torn Note Calculator
    r17_calc = client.post('/api/chat', json={'message': '500 note 65% area kizhinjirukku refund evlo'})
    assert r17_calc.status_code == 200
    calc_data = r17_calc.get_json()['data']
    assert '🧮 Live Torn Note Calculator' in calc_data['badge']
    assert '₹250' in calc_data['reply']
    print("   [OK] Interactive Live Torn Note Calculator verified (₹250 calculated for 65% of ₹500).")

    # Test Washed note in washing machine
    r17_wash = client.post('/api/chat', json={'message': 'washing machine-la thovachuten thanni nananjiruchu'})
    assert r17_wash.status_code == 200
    wash_data = r17_wash.get_json()['data']
    assert '🌊 Soiled / Wet Note Guide' in wash_data['badge']
    assert 'Soiled Banknote' in wash_data['reply']
    print("   [OK] Washed / Wet Banknote Soiled Note exchange verified.")

    # Test Toy money / Children Bank
    r17_toy = client.post('/api/chat', json={'message': 'change-la children bank note vandhuduchu'})
    assert r17_toy.status_code == 200
    toy_data = r17_toy.get_json()['data']
    assert '🤡 Toy Money Warning' in toy_data['badge']
    assert 'CHILDREN BANK' in toy_data['reply']
    print("   [OK] Children Bank / Toy Money scam protection verified.")

    # Test Bank Cashier refusal
    r17_refuse = client.post('/api/chat', json={'message': 'bank cashier note maatha mudiyadhu nu refuse panran'})
    assert r17_refuse.status_code == 200
    refuse_data = r17_refuse.get_json()['data']
    assert '🏛️ RBI Citizen Rights & Ombudsman' in refuse_data['badge']
    assert 'cms.rbi.org.in' in refuse_data['reply']
    print("   [OK] Bank Cashier Refusal & Ombudsman escalation verified.")

    # Test Fake Note Complaint Authority (Tamil / Tanglish query from user)
    r17_comp_ta = client.post('/api/chat', json={'message': 'fake note vanchunaa yaar kitta complaint panrathu theriyanum'})
    assert r17_comp_ta.status_code == 200
    comp_ta_data = r17_comp_ta.get_json()['data']
    assert 'புகார்' in comp_ta_data['badge']
    assert 'Annex-I' in comp_ta_data['reply']
    assert '1930' in comp_ta_data['reply']
    assert 'காவல் நிலையம்' in comp_ta_data['reply']
    print("   [OK] Fake Note Complaint Authority verified in Tamil (Bank, Police, Cyber Crime 1930).")

    # Test Fake Note Complaint Authority (English query)
    r17_comp_en = client.post('/api/chat', json={'message': 'who to complain if fake note received rbi police reporting', 'lang': 'english'})
    assert r17_comp_en.status_code == 200
    comp_en_data = r17_comp_en.get_json()['data']
    assert 'Official Complaint Authority' in comp_en_data['badge']
    assert 'Annex-I' in comp_en_data['reply']
    assert '1930' in comp_en_data['reply']
    assert 'Police' in comp_en_data['reply']
    print("   [OK] Fake Note Complaint Authority verified in English (Bank, Police, Cyber Crime 1930).")

    # 18. Testing Hybrid RAG (Retrieval-Augmented Generation) Engine
    print("18. Testing Hybrid RAG Engine (/api/rag/corpus and /api/rag/query)...")
    r18_corpus = client.get('/api/rag/corpus')
    assert r18_corpus.status_code == 200
    corpus_data = r18_corpus.get_json()
    assert corpus_data['status'] == 'success'
    assert corpus_data['total_documents'] >= 9
    print(f"   [OK] RAG Knowledge Base indexed with {corpus_data['total_documents']} statutory documents.")

    # Test RAG query with Tanglish query
    r18_query = client.post('/api/rag/query', json={
        'query': 'notela pen ezhudhirundha bank edukkuma',
        'top_k': 2
    })
    assert r18_query.status_code == 200
    rag_q_data = r18_query.get_json()['data']
    assert len(rag_q_data['retrieved_documents']) > 0
    assert 'PEN_WRITING_CLEAN_NOTE' in [d['id'] for d in rag_q_data['retrieved_documents']]
    print("   [OK] Hybrid RAG successfully retrieved Clean Note Policy for Tanglish pen scribbling query.")

    # Test RAG via Chatbot delegation
    r18_chat_rag = client.post('/api/chat', json={'message': 'rag use pannu'})
    assert r18_chat_rag.status_code == 200
    chat_rag_res = r18_chat_rag.get_json()['data']
    assert 'RAG Architecture' in chat_rag_res['badge']
    assert 'BNS 2023' in chat_rag_res['reply']
    print("   [OK] Chatbot successfully routes to RAG Architecture & Grounded Knowledge.")

    print("19. Testing Google Gemini Engine & API Endpoints (/api/gemini/status, /api/gemini/test)...")
    r19_status = client.get('/api/gemini/status')
    assert r19_status.status_code == 200
    status_data = r19_status.get_json()['data']
    assert 'configured' in status_data
    assert 'supported_models' in status_data
    assert 'gemini-1.5-flash' in status_data['supported_models']
    print(f"   [OK] Gemini status verified (Configured: {status_data['configured']}, Active: {status_data['active_model']}).")

    # Test empty API key validation
    r19_empty = client.post('/api/gemini/key', json={'api_key': ''})
    assert r19_empty.status_code == 400
    print("   [OK] Empty Gemini API key validation verified.")

    # Test connection test endpoint with invalid key rejection
    r19_test = client.post('/api/gemini/test', json={'api_key': 'invalid_test_key_123'})
    assert r19_test.status_code == 400
    print("   [OK] Gemini invalid key rejection verified.")

    print("\n>>> ALL 19 ADVANCED TESTS COMPLETED SUCCESSFULLY! <<<")

if __name__ == '__main__':
    run_tests()



