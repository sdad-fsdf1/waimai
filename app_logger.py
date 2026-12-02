import os
import time
from datetime import datetime
from collections import deque

class AppLogger:
    def __init__(self, max_logs=100):
        self.logs = deque(maxlen=max_logs)
        self.request_stats = {
            'total_requests': 0,
            'predict_requests': 0,
            'batch_requests': 0,
            'ai_advice_requests': 0,
            'what_if_requests': 0,
            'avg_response_time': 0,
            'response_times': deque(maxlen=100)
        }
        self.model_stats = {
            'models_loaded': False,
            'load_time': None,
            'bilstm_loaded': False,
            'tcn_loaded': False,
            'mlp_loaded': False,
            'tabnet_loaded': False
        }
        
    def log(self, level, message, source='app'):
        log_entry = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'level': level,
            'message': message,
            'source': source
        }
        self.logs.append(log_entry)
        print(f"[{log_entry['timestamp']}] [{level}] [{source}] {message}")
        
    def info(self, message, source='app'):
        self.log('INFO', message, source)
        
    def warn(self, message, source='app'):
        self.log('WARN', message, source)
        
    def error(self, message, source='app'):
        self.log('ERROR', message, source)
        
    def debug(self, message, source='app'):
        self.log('DEBUG', message, source)
        
    def record_request(self, endpoint, response_time):
        self.request_stats['total_requests'] += 1
        self.request_stats['response_times'].append(response_time)
        
        if endpoint == '/predict':
            self.request_stats['predict_requests'] += 1
        elif endpoint == '/batch':
            self.request_stats['batch_requests'] += 1
        elif endpoint == '/ai_advice':
            self.request_stats['ai_advice_requests'] += 1
        elif endpoint == '/what_if':
            self.request_stats['what_if_requests'] += 1
            
        times = list(self.request_stats['response_times'])
        self.request_stats['avg_response_time'] = sum(times) / len(times) if times else 0
        
    def update_model_stats(self, models_loaded, load_time, bilstm, tcn, mlp, tabnet):
        self.model_stats['models_loaded'] = models_loaded
        self.model_stats['load_time'] = load_time
        self.model_stats['bilstm_loaded'] = bilstm
        self.model_stats['tcn_loaded'] = tcn
        self.model_stats['mlp_loaded'] = mlp
        self.model_stats['tabnet_loaded'] = tabnet
        
    def get_logs(self):
        return list(self.logs)
    
    def get_stats(self):
        stats = {
            'request_stats': dict(self.request_stats),
            'model_stats': dict(self.model_stats),
            'recent_logs': list(self.logs)[-20:]
        }
        stats['request_stats']['response_times'] = list(self.request_stats['response_times'])
        return stats

logger = AppLogger()