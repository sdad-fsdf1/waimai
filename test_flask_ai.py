import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import sys
sys.path.insert(0, '.')

from app import app

print("测试Flask AI建议接口...")

with app.test_client() as client:
    try:
        response = client.post('/ai_advice', data={
            'lstm_mae': '12.5',
            'tcn_mae': '10.2',
            'lstm_r2': '0.78',
            'tcn_r2': '0.83',
            'error_details': '午高峰预测误差大',
            'dataset_info': '10000条订单记录',
            'advice_type': 'model'
        })
        
        print(f"状态码: {response.status_code}")
        print(f"响应长度: {len(response.data)}")
        
        if response.status_code == 200:
            content = response.data.decode('utf-8')
            if 'Internal Server Error' in content:
                print("检测到Internal Server Error")
            elif 'AI建议' in content or '分析结果' in content:
                print("页面正常加载，包含AI建议内容")
            else:
                print("页面加载成功，但未找到预期内容")
                print("前500字符:", content[:500])
        else:
            print(f"错误响应: {response.status_code}")
            
    except Exception as e:
        print(f"请求失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
