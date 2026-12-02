import subprocess
import sys

def main():
    print("="*60)
    print("外卖订单智能销量预测与运力调度辅助系统")
    print("="*60)
    print()
    print("请选择操作：")
    print("1. 训练模型")
    print("2. 启动Web应用")
    print("3. 生成数据分析图表")
    print("4. 训练并启动Web应用")
    print("5. 退出")
    print()
    
    choice = input("请输入选项 (1-5): ")
    
    if choice == '1':
        print("正在训练模型...")
        subprocess.run([sys.executable, 'trainer.py'])
    elif choice == '2':
        print("正在启动Web应用...")
        subprocess.run([sys.executable, 'app.py'])
    elif choice == '3':
        print("正在生成数据分析图表...")
        subprocess.run([sys.executable, 'data_visualizer.py'])
    elif choice == '4':
        print("正在训练模型...")
        subprocess.run([sys.executable, 'trainer.py'])
        print()
        print("正在启动Web应用...")
        subprocess.run([sys.executable, 'app.py'])
    elif choice == '5':
        print("退出系统")
        sys.exit(0)
    else:
        print("无效选项，请重新输入")
        main()

if __name__ == '__main__':
    main()