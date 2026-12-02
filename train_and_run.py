import os
import sys

print("="*60)
print("外卖订单智能销量预测与运力调度辅助系统")
print("训练并启动 Web 应用")
print("="*60)
print()

print("步骤1: 训练模型...")
os.system(f'"{sys.executable}" trainer.py')

print()
print("步骤2: 启动Web应用...")
os.system(f'"{sys.executable}" app.py')