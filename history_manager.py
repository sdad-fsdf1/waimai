import sqlite3
import os
import json
from datetime import datetime
from config import OUTPUT_DIR

class HistoryManager:
    def __init__(self):
        self.db_path = os.path.join(OUTPUT_DIR, 'predictions.db')
        self._init_db()
    
    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                type TEXT NOT NULL,
                features TEXT NOT NULL,
                bilstm_time REAL,
                tcn_time REAL,
                mlp_time REAL,
                tabnet_time REAL,
                avg_time REAL,
                confidence_info TEXT,
                feature_importance TEXT,
                models_used TEXT
            )
        ''')
        
        # Dynamically add any missing columns for schema migration
        cursor.execute('PRAGMA table_info(predictions)')
        existing_columns = {col[1] for col in cursor.fetchall()}
        
        required_columns = {
            'bilstm_time': 'REAL',
            'tcn_time': 'REAL',
            'mlp_time': 'REAL',
            'tabnet_time': 'REAL',
            'avg_time': 'REAL',
            'confidence_info': 'TEXT',
            'feature_importance': 'TEXT',
            'models_used': 'TEXT'
        }
        
        for col_name, col_type in required_columns.items():
            if col_name not in existing_columns:
                cursor.execute(f'ALTER TABLE predictions ADD COLUMN {col_name} {col_type}')
        
        conn.commit()
        conn.close()
    
    def save_prediction(self, features_dict, bilstm_time=None, tcn_time=None, 
                       mlp_time=None, tabnet_time=None, avg_time=None, 
                       confidence_info=None, feature_importance=None, pred_type='single',
                       models_used=None):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO predictions (timestamp, type, features, bilstm_time, tcn_time, 
                                    mlp_time, tabnet_time, avg_time, 
                                    confidence_info, feature_importance, models_used)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            datetime.now().isoformat(),
            pred_type,
            json.dumps(features_dict, ensure_ascii=False),
            bilstm_time,
            tcn_time,
            mlp_time,
            tabnet_time,
            avg_time,
            json.dumps(confidence_info, ensure_ascii=False) if confidence_info else None,
            json.dumps(feature_importance, ensure_ascii=False) if feature_importance else None,
            models_used
        ))
        
        conn.commit()
        conn.close()
    
    def get_history(self, limit=100, offset=0):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM predictions 
            ORDER BY timestamp DESC 
            LIMIT ? OFFSET ?
        ''', (limit, offset))
        
        results = cursor.fetchall()
        
        # Get column names to handle dynamic schema
        cursor.execute('PRAGMA table_info(predictions)')
        col_names = [col[1] for col in cursor.fetchall()]
        conn.close()
        
        history = []
        for row in results:
            record = dict(zip(col_names, row))
            history.append({
                'id': record['id'],
                'timestamp': record['timestamp'],
                'type': record['type'],
                'features': json.loads(record['features']) if record['features'] and record['features'].strip() else {},
                'bilstm_time': record.get('bilstm_time'),
                'tcn_time': record.get('tcn_time'),
                'mlp_time': record.get('mlp_time'),
                'tabnet_time': record.get('tabnet_time'),
                'avg_time': record.get('avg_time'),
                'confidence_info': json.loads(record['confidence_info']) if record.get('confidence_info') and record['confidence_info'].strip() else None,
                'feature_importance': json.loads(record['feature_importance']) if record.get('feature_importance') and record['feature_importance'].strip() else None,
                'models_used': record.get('models_used')
            })
        
        return history
    
    def get_total_count(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*) FROM predictions')
        count = cursor.fetchone()[0]
        
        conn.close()
        return count
    
    def get_by_id(self, pred_id):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM predictions WHERE id = ?', (pred_id,))
        row = cursor.fetchone()
        
        if row:
            # Get column names to handle dynamic schema
            cursor.execute('PRAGMA table_info(predictions)')
            col_names = [col[1] for col in cursor.fetchall()]
            record = dict(zip(col_names, row))
            conn.close()
            
            return {
                'id': record['id'],
                'timestamp': record['timestamp'],
                'type': record['type'],
                'features': json.loads(record['features']) if record['features'] and record['features'].strip() else {},
                'bilstm_time': record.get('bilstm_time'),
                'tcn_time': record.get('tcn_time'),
                'mlp_time': record.get('mlp_time'),
                'tabnet_time': record.get('tabnet_time'),
                'avg_time': record.get('avg_time'),
                'confidence_info': json.loads(record['confidence_info']) if record.get('confidence_info') and record['confidence_info'].strip() else None,
                'feature_importance': json.loads(record['feature_importance']) if record.get('feature_importance') and record['feature_importance'].strip() else None,
                'models_used': record.get('models_used')
            }
        conn.close()
        return None
    
    def delete_prediction(self, pred_id):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('DELETE FROM predictions WHERE id = ?', (pred_id,))
        conn.commit()
        
        deleted = cursor.rowcount > 0
        conn.close()
        
        return deleted
    
    def clear_all(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('DELETE FROM predictions')
        conn.commit()
        
        deleted = cursor.rowcount
        conn.close()
        
        return deleted

if __name__ == '__main__':
    manager = HistoryManager()
    
    sample_features = {
        'Delivery_person_Age': 30,
        'Delivery_person_Ratings': 4.5,
        'delivery_distance': 2.5,
        'Weatherconditions': 'conditions Sunny',
        'Road_traffic_density': 'Medium ',
        'Type_of_order': 'Meal',
        'City': 'Urban'
    }
    
    manager.save_prediction(sample_features, 25.5, 24.8, 26.2, 25.0, 25.38)
    
    history = manager.get_history()
    print(f"Total records: {manager.get_total_count()}")
    print(f"Latest record: {history[0]}")
