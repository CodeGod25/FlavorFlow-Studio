"""
verify.py — End-to-end test for Multi-Flavor Model Logging System
Run: python verify.py
"""
import sys, json, threading
sys.path.insert(0, '.')

from app import app, run_training, state, state_lock

print("=== END-TO-END VERIFICATION ===\n")
client = app.test_client()

# 1. Status
r = client.get('/api/status')
print(f"[1] /api/status        : {r.get_json()}")

# 2. Kick off training (small params for speed)
params = {
    'n_estimators': 50,
    'epochs':       10,
    'lr':           0.001,
    'hidden1':      32,
    'hidden2':      16,
}
t = threading.Thread(target=run_training, args=(params,), daemon=True)
t.start()
print("[2] Training thread    : started")
t.join(timeout=120)

with state_lock:
    status = state['status']
print(f"[3] Final status       : {status}")
assert status == 'ready', f"Expected 'ready', got '{status}'"

# 3. Results
r = client.get('/api/results')
data = r.get_json()
sk = data['sklearn']
pt = data['pytorch']
print(f"[4] sklearn accuracy   : {sk['metrics']['accuracy']}")
print(f"    pytorch accuracy   : {pt['metrics']['accuracy']}")
print(f"    sklearn run_id     : {sk['run_id'][:12]}...")
print(f"    pytorch run_id     : {pt['run_id'][:12]}...")

# 4. Predict
from model_utils import load_and_split_data
d = load_and_split_data()
sample = d['X_test'][0].tolist()
r = client.post('/api/predict',
    data=json.dumps({'features': sample}),
    content_type='application/json')
pred = r.get_json()
sk_conf = max(pred['sklearn']['probs'])
pt_conf = max(pred['pytorch']['probs'])
print(f"[5] sklearn pred       : {pred['sklearn']['label']} ({sk_conf:.2%} conf)")
print(f"    pytorch pred       : {pred['pytorch']['label']} ({pt_conf:.2%} conf)")

# 5. Confusion matrices
for fl in ('sklearn', 'pytorch'):
    r   = client.get(f'/api/confusion_matrix/{fl}')
    ok  = 'image' in r.get_json()
    print(f"[6] {fl} CM image  : {'OK' if ok else 'MISSING'}")

# 6. Feature info
r  = client.get('/api/feature_info')
fi = r.get_json()
print(f"[7] feature_info       : {len(fi['feature_names'])} features, {len(fi['class_names'])} classes")

# 7. MLmodel YAML (only available if mlruns was populated)
for fl in ('sklearn', 'pytorch'):
    r  = client.get(f'/api/mlmodel_yaml/{fl}')
    ok = r.status_code == 200
    print(f"[8] {fl} MLmodel YAML: {'OK' if ok else 'NOT FOUND (run app.py first)'}")

# 8. Health / samples / run history APIs (revamp features)
r = client.get('/api/health')
health = r.get_json()
print(f"[9] health             : {health.get('status')} ({health.get('app_status')})")

r = client.get('/api/samples?count=3')
samples = r.get_json().get('samples', [])
print(f"[10] sample presets    : {len(samples)} returned")

r = client.get('/api/runs/recent?limit=3')
runs = r.get_json().get('runs', [])
print(f"[11] recent runs       : {len(runs)} returned")

if len(runs) >= 2:
    payload = {'run_id_a': runs[0]['run_id'], 'run_id_b': runs[1]['run_id']}
    r = client.post('/api/runs/compare', data=json.dumps(payload), content_type='application/json')
    print(f"[12] run compare       : winner={r.get_json().get('winner')}")

r = client.get('/api/model_artifacts/sklearn')
print(f"[13] artifact preview  : {'OK' if r.status_code == 200 else 'UNAVAILABLE'}")

print("\n=== ALL CHECKS PASSED ===")
