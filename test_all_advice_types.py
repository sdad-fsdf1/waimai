import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import sys
sys.path.insert(0, '.')

from app import app

print("Testing all 4 AI advice types...")

test_data = {
    'lstm_mae': '12.5',
    'tcn_mae': '10.2',
    'lstm_r2': '0.78',
    'tcn_r2': '0.83',
    'error_details': 'peak hour prediction error',
    'dataset_info': '10000 order records'
}

advice_types = ['model', 'competition', 'deployment', 'comprehensive']
type_names = {
    'model': 'Model Optimization',
    'competition': 'Competition Advice',
    'deployment': 'Deployment Advice',
    'comprehensive': 'Comprehensive Analysis'
}

with app.test_client() as client:
    for adv_type in advice_types:
        print("\n--- Testing: " + type_names[adv_type] + " ---")
        try:
            data = test_data.copy()
            data['advice_type'] = adv_type
            
            response = client.post('/ai_advice', data=data)
            print("Status code: " + str(response.status_code))
            
            if response.status_code == 200:
                content = response.data.decode('utf-8')
                if 'Internal Server Error' in content:
                    print("ERROR: Internal Server Error detected")
                elif 'AI分析结果' in content or 'AI建议' in content:
                    print("SUCCESS: Page loaded correctly")
                else:
                    print("WARNING: Page loaded but expected content not found")
            else:
                print("ERROR: Response code " + str(response.status_code))
                
        except Exception as e:
            print("ERROR: Request failed - " + str(type(e).__name__) + ": " + str(e))

print("\n--- All tests completed ---")
