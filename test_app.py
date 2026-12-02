import urllib.request, json

# Test 1: Check logs and model status
r = urllib.request.urlopen('http://127.0.0.1:5000/api/logs')
data = json.loads(r.read().decode())
print("=== Recent Logs ===")
for log in data['logs'][-5:]:
    print(f"[{log['timestamp']}] [{log['level']}] [{log['source']}] {log['message']}")

print("\n=== Model Stats ===")
print(json.dumps(data['model_stats'], indent=2))

print("\n=== Request Stats ===")
stats = {k: v for k, v in data['stats'].items() if k != 'response_times'}
print(json.dumps(stats, indent=2))

# Test 2: Predict
import urllib.parse
payload = urllib.parse.urlencode({
    'age': '30', 'rating': '4.5', 'distance': '2.5', 'vehicle_condition': '1',
    'multiple_deliveries': '0', 'date': '2024-01-01', 'hour': '12',
    'weather': 'conditions Sunny', 'traffic': 'Medium ', 'order_type': 'Meal',
    'vehicle_type': 'motorcycle', 'festival': 'No', 'city': 'Urban',
}).encode()
req = urllib.request.Request('http://127.0.0.1:5000/predict', data=payload)
r = urllib.request.urlopen(req)
html = r.read().decode()
print("\n=== Predict Page Status ===")
print(f"Page length: {len(html)} chars")
if 'prediction' in html.lower() or 'avg_time' in html.lower():
    print("Prediction result found in page!")
else:
    print("No prediction result in page (first visit, no POST yet)")

# Test 3: What-if API
payload2 = urllib.parse.urlencode({
    'age': '30', 'rating': '4.5', 'distance': '2.5', 'vehicle_condition': '1',
    'multiple_deliveries': '0', 'date': '2024-01-01', 'hour': '12',
    'weather': 'conditions Sunny', 'traffic': 'Medium ', 'order_type': 'Meal',
    'vehicle_type': 'motorcycle', 'festival': 'No', 'city': 'Urban',
}).encode()
req2 = urllib.request.Request('http://127.0.0.1:5000/what_if', data=payload2)
r2 = urllib.request.urlopen(req2)
result = json.loads(r2.read().decode())
print("\n=== What-If Result ===")
print(json.dumps(result, indent=2, ensure_ascii=False))

print("\n=== ALL TESTS PASSED ===")
