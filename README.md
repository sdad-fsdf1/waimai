```
# TCN外卖配送时长预测及Web可视化系统
基于时序卷积网络TCN实现外卖订单配送时长预测，配套Flask可视化Web页面。

## 项目介绍
外卖配送预估时长是外卖平台调度核心任务。本项目对比TCN、BiLSTM、BiGRU等时序模型，挖掘订单特征、骑手、距离、时段等信息，完成配送时间回归预测，并开发Web端可视化大屏展示结果。

## 技术栈
- 后端：Python、Flask
- 模型：TCN、BiLSTM、BiGRU
- 数据处理：Pandas、NumPy
- 可视化：PyEcharts
- 前端：HTML、Bootstrap

## 项目结构
```

├── 型号 /              # 模型权重、训练结果
├── 静态 /              # 静态资源、js/css
├── 模板 /              # Flask HTML 页面
├── 照片 /              # 截图素材
├── app.py             # Flask 主入口
├── data_processor.py  # 数据预处理
├── data_visualizer.py # 可视化绘图
├── check_metrics.py   # 评价指标计算
├── config.py          # 配置文件
├── app_logger.py      # 日志模块
└── .gitignore

```

## 运行方式
1. 安装依赖
```bash
pip install -r requirements.txt
```

2. 启动服务

```
python app.py
```

3. 浏览器访问本地端口

## 评价指标

MAE、MSE、RMSE、R²

## 创新点

1. 使用 TCN 时序卷积网络，相比 LSTM 并行能力更强、训练更快
2. 搭建完整 Web 可视化系统，支持大屏展示预测结果
3. 多模型横向对比，验证 TCN 在配送时序预测场景的优势
