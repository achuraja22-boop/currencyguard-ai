"""
Unit and integration tests for CurrencyGuard AI Flask Application.
"""

from app import app

def run_tests():
    client = app.test_client()

    print("1. Testing GET / (Home Page)...")
    r1 = client.get('/')
    assert r1.status_code == 200, f"Home failed: {r1.status_code}"
    print("   [OK] Home page loaded.")

    print("2. Testing GET /api/samples...")
    r2 = client.get('/api/samples')
    assert r2.status_code == 200
    samples = r2.get_json()['samples']
    assert len(samples) >= 7, f"Expected at least 7 samples, got {len(samples)}"
    print(f"   [OK] Loaded {len(samples)} test banknote specimens.")

    print("3. Testing POST /api/verify/image with Authentic INR 500...")
    r3 = client.post('/api/verify/image', json={'sample_filename': 'sample_500_authentic.png'})
    assert r3.status_code == 200
    data3 = r3.get_json()['data']
    print(f"   [OK] Result: {data3['verdict']} - Score: {data3['composite_authenticity_score']}%")
    assert 'GENUINE' in data3['verdict']

    print("4. Testing POST /api/verify/image with Counterfeit INR 500...")
    r4 = client.post('/api/verify/image', json={'sample_filename': 'sample_500_counterfeit_blur.png'})
    assert r4.status_code == 200
    data4 = r4.get_json()['data']
    print(f"   [OK] Result: {data4['verdict']} - Score: {data4['composite_authenticity_score']}%")
    assert 'COUNTERFEIT' in data4['verdict']

    print("5. Testing POST /api/predict/ml (Tabular ML)...")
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

    print("\n>>> ALL TESTS COMPLETED SUCCESSFULLY! <<<")

if __name__ == '__main__':
    run_tests()

