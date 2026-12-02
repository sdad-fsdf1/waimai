import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from config import STATIC_DIR, DATASET_PATH

class DataVisualizer:
    def __init__(self, df=None):
        if df is None:
            self.df = pd.read_csv(DATASET_PATH, low_memory=False)
        else:
            self.df = df
        
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
    
    def _prepare(self):
        """Common preprocessing for all charts."""
        self.df['Order_Date'] = pd.to_datetime(self.df['Order_Date'], format='%d-%m-%Y', errors='coerce')
        self.df['hour'] = pd.to_datetime(self.df['Time_Orderd'], errors='coerce').dt.hour.fillna(12).astype(int)
        self.df['dayofweek'] = self.df['Order_Date'].dt.dayofweek.fillna(0).astype(int)
        self.df['is_weekend'] = (self.df['dayofweek'] >= 5).astype(int)
    
    def plot_weekday_weekend_distribution(self, save_path=None):
        self._prepare()
        
        weekday_data = self.df[self.df['is_weekend'] == 0].groupby('dayofweek').size()
        weekend_data = self.df[self.df['is_weekend'] == 1].groupby('dayofweek').size()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars1 = ax.bar(weekday_data.index - 0.2, weekday_data.values, width=0.4, label='工作日', color='#4CAF50')
        bars2 = ax.bar(weekend_data.index + 0.2, weekend_data.values, width=0.4, label='周末', color='#FF9800')
        
        ax.set_xlabel('星期')
        ax.set_ylabel('订单数量')
        ax.set_title('工作日/周末订单分布')
        ax.set_xticks([0, 1, 2, 3, 4, 5, 6])
        ax.set_xticklabels(['周一', '周二', '周三', '周四', '周五', '周六', '周日'])
        ax.legend()
        
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}', ha='center', va='bottom')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
    
    def plot_peak_hours(self, save_path=None):
        self._prepare()
        
        hourly_counts = self.df.groupby('hour').size()
        
        morning_peak = hourly_counts.loc[6:10].sum() if 6 in hourly_counts.index else 0
        noon_peak = hourly_counts.loc[11:13].sum() if 11 in hourly_counts.index else 0
        evening_peak = hourly_counts.loc[17:19].sum() if 17 in hourly_counts.index else 0
        other = hourly_counts.sum() - morning_peak - noon_peak - evening_peak
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        ax1.plot(hourly_counts.index, hourly_counts.values, marker='o', color='#2196F3')
        ax1.axvspan(6, 10, alpha=0.2, color='orange', label='早高峰')
        ax1.axvspan(11, 13, alpha=0.2, color='red', label='午高峰')
        ax1.axvspan(17, 19, alpha=0.2, color='purple', label='晚高峰')
        ax1.set_xlabel('小时')
        ax1.set_ylabel('订单数量')
        ax1.set_title('各时段订单分布')
        ax1.set_xticks(range(24))
        ax1.legend()
        
        peaks = ['早高峰(6-10点)', '午高峰(11-13点)', '晚高峰(17-19点)', '其他时段']
        counts = [morning_peak, noon_peak, evening_peak, other]
        
        ax2.bar(peaks, counts, color=['#FF9800', '#F44336', '#9C27B0', '#9E9E9E'])
        ax2.set_xlabel('时段')
        ax2.set_ylabel('订单数量')
        ax2.set_title('各高峰时段订单对比')
        
        for i, v in enumerate(counts):
            ax2.text(i, v, f'{int(v)}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
    
    def plot_weather_comparison(self, save_path=None):
        self._prepare()
        
        weather_counts = self.df['Weatherconditions'].value_counts()
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        colors = ['#FFD700', '#4FC3F7', '#FF5722', '#9E9E9E', '#FFC107', '#8BC34A']
        bars = ax.bar(range(len(weather_counts)), weather_counts.values, 
                     color=colors[:len(weather_counts)])
        
        ax.set_xticks(range(len(weather_counts)))
        ax.set_xticklabels(weather_counts.index, rotation=45, ha='right')
        ax.set_xlabel('天气类型')
        ax.set_ylabel('订单数量')
        ax.set_title('不同天气条件下的订单对比')
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
    
    def plot_traffic_comparison(self, save_path=None):
        self._prepare()
        
        traffic_counts = self.df['Road_traffic_density'].value_counts()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = ['#4CAF50', '#FF9800', '#F44336', '#9C27B0']
        bars = ax.bar(range(len(traffic_counts)), traffic_counts.values,
                     color=colors[:len(traffic_counts)])
        
        ax.set_xticks(range(len(traffic_counts)))
        ax.set_xticklabels(traffic_counts.index, rotation=45, ha='right')
        ax.set_xlabel('交通密度')
        ax.set_ylabel('订单数量')
        ax.set_title('不同交通密度下的订单对比')
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
    
    def plot_order_type(self, save_path=None):
        self._prepare()
        
        order_counts = self.df['Type_of_order'].value_counts()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = ['#7E57C2', '#42A5F5', '#66BB6A', '#FFA726']
        bars = ax.bar(range(len(order_counts)), order_counts.values,
                     color=colors[:len(order_counts)])
        
        ax.set_xticks(range(len(order_counts)))
        ax.set_xticklabels(order_counts.index, rotation=45, ha='right')
        ax.set_xlabel('订单类型')
        ax.set_ylabel('订单数量')
        ax.set_title('各类型订单分布')
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
    
    def plot_delivery_time_distribution(self, save_path=None):
        self._prepare()
        
        times = self.df['Time_taken(min)'].astype(str).str.extract(r'(\d+)').astype(float).dropna()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(times, bins=50, color='#DB2777', alpha=0.7, edgecolor='white')
        ax.set_xlabel('配送时长 (分钟)')
        ax.set_ylabel('频次')
        ax.set_title('配送时长分布')
        ax.axvline(times.mean(), color='red', linestyle='--', label=f'均值: {times.mean():.1f}min')
        ax.axvline(times.median(), color='blue', linestyle='--', label=f'中位数: {times.median():.1f}min')
        ax.legend()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
    
    def generate_all_charts(self):
        os.makedirs(STATIC_DIR, exist_ok=True)
        
        self.plot_weekday_weekend_distribution(os.path.join(STATIC_DIR, 'weekday_weekend.png'))
        self.plot_peak_hours(os.path.join(STATIC_DIR, 'peak_hours.png'))
        self.plot_weather_comparison(os.path.join(STATIC_DIR, 'weather_comparison.png'))
        self.plot_traffic_comparison(os.path.join(STATIC_DIR, 'traffic_comparison.png'))
        self.plot_order_type(os.path.join(STATIC_DIR, 'restaurant_type.png'))
        self.plot_delivery_time_distribution(os.path.join(STATIC_DIR, 'delivery_time_dist.png'))
        
        print("All charts generated successfully!")

if __name__ == '__main__':
    viz = DataVisualizer()
    viz.generate_all_charts()
