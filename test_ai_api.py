import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from llm_integrator import LLMAnalyzer
from config import ZHIPU_API_KEY

print("测试AI API连接...")

try:
    analyzer = LLMAnalyzer(api_key=ZHIPU_API_KEY)
    
    sample_metrics = {
        "LSTM": {"MAE": 12.5, "R²": 0.78},
        "TCN": {"MAE": 10.2, "R²": 0.83}
    }
    
    sample_errors = "午高峰时段预测误差较大"
    sample_dataset = "外卖订单数据集，包含约10000条记录"
    
    print("开始调用模型优化建议...")
    result = analyzer.get_model_optimization_suggestions(sample_metrics, sample_errors, sample_dataset)
    print(f"调用成功！结果长度: {len(result)}")
    print("-" * 50)
    print(result[:200] + "..." if len(result) > 200 else result)
    
except Exception as e:
    print(f"调用失败: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
