import urllib.request, json

# Test /compare
print("=== Testing /compare ===")
try:
    r = urllib.request.urlopen('http://127.0.0.1:5000/compare')
    print(f"Status: {r.status}, Length: {len(r.read())}")
except urllib.error.HTTPError as e:
    print(f"Error: {e.code} {e.reason}")
    print(e.read().decode()[:500])

# Test /batch with raw_order_records.csv.csv
print("\n=== Testing /batch with raw_order_records.csv.csv ===")
import urllib.parse
boundary = "----TestBoundary123456"
body = (
    f"--{boundary}\r\n"
    f'Content-Disposition: form-data; name="file"; filename="raw_order_records.csv.csv"\r\n'
    f"Content-Type: text/csv\r\n\r\n"
    f"order_id,order_date,customer_age,restaurant_type,order_value,delivery_distance_km,delivery_time_minutes,payment_method,delivery_partner_rating,order_status\r\n"
    f"1,2024-11-05,62,Indian,497.51,11.07,79,UPI,3.9,Cancelled\r\n"
    f"2,2024-08-20,35,Bakery,232.32,5.83,69,Wallet,2.7,Cancelled\r\n"
    f"3,2024-02-28,34,Italian,540.82,3.61,70,Wallet,3.4,Cancelled\r\n"
    f"--{boundary}\r\n"
    f'Content-Disposition: form-data; name="models"\r\n\r\n'
    f"bilstm\r\n"
    f"--{boundary}\r\n"
    f'Content-Disposition: form-data; name="models"\r\n\r\n'
    f"tcn\r\n"
    f"--{boundary}\r\n"
    f'Content-Disposition: form-data; name="models"\r\n\r\n'
    f"mlp\r\n"
    f"--{boundary}\r\n"
    f'Content-Disposition: form-data; name="models"\r\n\r\n'
    f"tabnet\r\n"
    f"--{boundary}--\r\n"
).encode()

req = urllib.request.Request(
    'http://127.0.0.1:5000/batch',
    data=body,
    headers={'Content-Type': f'multipart/form-data; boundary={boundary}'}
)
try:
    r2 = urllib.request.urlopen(req)
    html = r2.read().decode()
    print(f"Status: {r2.status}, Length: {len(html)}")
    if '500' not in html[:100] and 'Internal Server Error' not in html:
        print("Batch prediction: SUCCESS")
    else:
        print("Batch prediction: FAILED")
        print(html[:500])
except urllib.error.HTTPError as e:
    print(f"Error: {e.code} {e.reason}")
    print(e.read().decode()[:500])

# Check logs
print("\n=== Recent Logs ===")
r3 = urllib.request.urlopen('http://127.0.0.1:5000/api/logs')
d = json.loads(r3.read())
for l in d['logs'][-5:]:
    print(f"[{l['timestamp']}] [{l['level']}] [{l['source']}] {l['message']}")
