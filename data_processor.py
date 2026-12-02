import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from config import DATASET_PATH, TEST_DATASET_PATH, FEATURES, MODEL_CONFIG, TARGET, SAMPLE_WEIGHTS, RAINY_CONDITIONS, PEAK_HOURS, MODEL_DIR
import torch
from torch.utils.data import TensorDataset, DataLoader
import os
import pickle

CACHE_PATH = os.path.join(MODEL_DIR, 'preprocessed_cache.pkl')

class DataProcessor:
    def __init__(self):
        self.df = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.embedding_dim = {}
        self.window_size = MODEL_CONFIG['bilstm']['window_size']
        self.feature_cols = []
        self.categorical_cols = []
        self.target_col = TARGET

    def load_data(self):
        self.df = pd.read_csv(DATASET_PATH, low_memory=False)
        return self.df

    def load_cached(self):
        if os.path.exists(CACHE_PATH):
            with open(CACHE_PATH, 'rb') as f:
                cache = pickle.load(f)
            self.df = cache['df']
            self.label_encoders = cache['label_encoders']
            self.embedding_dim = cache['embedding_dim']
            self.feature_cols = cache['feature_cols']
            self.categorical_cols = cache['categorical_cols']
            self.scaler = cache['scaler']
            return True
        return False

    def save_cache(self):
        cache = {
            'df': self.df,
            'label_encoders': self.label_encoders,
            'embedding_dim': self.embedding_dim,
            'feature_cols': self.feature_cols,
            'categorical_cols': self.categorical_cols,
            'scaler': self.scaler,
        }
        with open(CACHE_PATH, 'wb') as f:
            pickle.dump(cache, f)

    def load_test_data(self):
        return pd.read_csv(TEST_DATASET_PATH, low_memory=False)

    def calculate_distance(self, lat1, lon1, lat2, lon2):
        R = 6371
        dlat = np.radians(lat2 - lat1)
        dlon = np.radians(lon2 - lon1)
        a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
        return R * c

    def clean_data(self):
        self.df = self.df.replace({'NaN ': np.nan, 'NaN': np.nan})
        
        for col in FEATURES['numeric']:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
                self.df[col] = self.df[col].fillna(self.df[col].median())
        
        for col in FEATURES['categorical']:
            if col in self.df.columns:
                self.df[col] = self.df[col].astype(str).str.strip()
                mode_val = self.df[col].mode()[0] if not self.df[col].mode().empty else ''
                self.df[col] = self.df[col].fillna(mode_val)

        return self.df

    def add_sample_weight_tags(self):
        self.df['is_rainy'] = self.df['Weatherconditions'].isin(RAINY_CONDITIONS).astype(int)
        self.df['is_peak_hour'] = self.df['hour'].isin(PEAK_HOURS).astype(int)
        self.df['is_holiday'] = (self.df['Festival'] == 'Yes').astype(int)
        
        self.df['sample_weight'] = SAMPLE_WEIGHTS['normal']
        self.df.loc[self.df['is_rainy'] == 1, 'sample_weight'] = SAMPLE_WEIGHTS['rainy']
        self.df.loc[self.df['is_peak_hour'] == 1, 'sample_weight'] = SAMPLE_WEIGHTS['peak_hour']
        self.df.loc[self.df['is_holiday'] == 1, 'sample_weight'] = SAMPLE_WEIGHTS['holiday']
        self.df.loc[(self.df['is_rainy'] == 1) & (self.df['is_peak_hour'] == 1), 'sample_weight'] = \
            max(SAMPLE_WEIGHTS['rainy'], SAMPLE_WEIGHTS['peak_hour'])

    def preprocess(self):
        import time
        t0 = time.time()
        self.clean_data()
        
        # Calculate distance
        self.df['Delivery_distance_km'] = self.calculate_distance(
            self.df['Restaurant_latitude'].values,
            self.df['Restaurant_longitude'].values,
            self.df['Delivery_location_latitude'].values,
            self.df['Delivery_location_longitude'].values
        )
        
        # Parse dates and create time features
        self.df['Order_Date'] = pd.to_datetime(self.df['Order_Date'], format='%d-%m-%Y', errors='coerce')
        self.df['hour'] = pd.to_datetime(self.df['Time_Orderd'], format='%H:%M:%S', errors='coerce').dt.hour.fillna(12).astype(int)
        self.df['dayofweek'] = self.df['Order_Date'].dt.dayofweek.fillna(0).astype(int)
        self.df['month'] = self.df['Order_Date'].dt.month.fillna(1).astype(int)
        self.df['is_weekend'] = (self.df['dayofweek'] >= 5).astype(int)
        
        self.add_sample_weight_tags()
        
        # Process target
        if self.target_col in self.df.columns:
            self.df[self.target_col] = self.df[self.target_col].astype(str).str.extract(r'(\d+)').astype(float)
            self.df[self.target_col] = self.df[self.target_col].fillna(self.df[self.target_col].median())
        
        self.df = self.df.dropna(subset=['Order_Date', 'hour', self.target_col])
        
        # Create date_hour key for aggregation
        self.df['date_hour'] = self.df['Order_Date'].dt.strftime('%Y-%m-%d') + '_' + self.df['hour'].astype(str)
        
        # Single groupby aggregation
        agg_dict = {
            self.target_col: 'mean',
            'Delivery_person_Age': 'mean',
            'Delivery_person_Ratings': 'mean',
            'Delivery_distance_km': 'mean',
            'Vehicle_condition': 'mean',
            'multiple_deliveries': 'mean',
            'is_weekend': 'first',
            'dayofweek': 'first',
            'month': 'first',
            'hour': 'first',
            'is_rainy': 'max',
            'is_peak_hour': 'max',
            'is_holiday': 'max',
            'sample_weight': 'mean',
            'Weatherconditions': 'first',
            'Road_traffic_density': 'first',
            'Type_of_order': 'first',
            'Type_of_vehicle': 'first',
            'Festival': 'first',
            'City': 'first',
        }
        hourly_data = self.df.groupby('date_hour').agg(agg_dict).reset_index()
        
        # Sort by date
        hourly_data['date'] = pd.to_datetime(hourly_data['date_hour'].str.split('_').str[0])
        hourly_data = hourly_data.sort_values('date')
        self.df = hourly_data
        
        # Create _mode columns before encoding
        cat_cols_map = {
            'Weatherconditions': 'weather_mode',
            'Road_traffic_density': 'traffic_mode',
            'Type_of_order': 'order_type_mode',
            'Type_of_vehicle': 'vehicle_type_mode',
            'Festival': 'festival_mode',
            'City': 'city_mode'
        }
        for orig_col, new_col in cat_cols_map.items():
            if orig_col in self.df.columns:
                self.df[new_col] = self.df[orig_col].fillna('Unknown')
        
        # Encode categorical columns
        self.encode_categorical()
        
        print(f"[TIME] TOTAL preprocess: {time.time()-t0:.1f}s")
        return self.df

    def encode_categorical(self):
        cat_cols_map = {
            'Weatherconditions': 'weather_mode',
            'Road_traffic_density': 'traffic_mode',
            'Type_of_order': 'order_type_mode',
            'Type_of_vehicle': 'vehicle_type_mode',
            'Festival': 'festival_mode',
            'City': 'city_mode'
        }
        
        for orig_col, new_col in cat_cols_map.items():
            if orig_col not in self.df.columns:
                continue
            
            # Fill NaN in both columns BEFORE encoding
            self.df[orig_col] = self.df[orig_col].fillna('Unknown').astype(str)
            if new_col in self.df.columns:
                self.df[new_col] = self.df[new_col].fillna('Unknown').astype(str)
            
            # Fit on combined unique values to ensure all classes are covered
            if new_col in self.df.columns:
                all_vals = pd.concat([self.df[orig_col], self.df[new_col]]).unique()
            else:
                all_vals = self.df[orig_col].unique()
            
            le = LabelEncoder()
            le.fit(all_vals)
            self.label_encoders[orig_col] = le
            self.embedding_dim[orig_col] = len(le.classes_)
            
            # Transform both columns
            if new_col in self.df.columns:
                self.df[new_col] = le.transform(self.df[new_col])
            self.df[orig_col] = le.transform(self.df[orig_col])

    def create_features(self):
        features = [
            'Delivery_person_Age', 'Delivery_person_Ratings', 'Delivery_distance_km',
            'Vehicle_condition', 'multiple_deliveries', 'is_weekend', 'dayofweek',
            'month', 'hour', 'weather_mode', 'traffic_mode', 'order_type_mode',
            'vehicle_type_mode', 'festival_mode', 'city_mode'
        ]
        self.feature_cols = [f for f in features if f in self.df.columns]
        
        cat_features = ['weather_mode', 'traffic_mode', 'order_type_mode', 
                        'vehicle_type_mode', 'festival_mode', 'city_mode']
        self.categorical_cols = [f for f in cat_features if f in self.df.columns]
        
        return self.feature_cols, self.target_col

    def normalize_data(self):
        numeric_features = [f for f in self.feature_cols if f not in self.categorical_cols]
        self.df[numeric_features] = self.scaler.fit_transform(self.df[numeric_features])

    def create_sliding_window(self, data, target, weights, window_size):
        X, y, w = [], [], []
        for i in range(window_size, len(data)):
            X.append(data[i-window_size:i])
            y.append(target[i])
            w.append(weights[i])
        return np.array(X), np.array(y), np.array(w)

    def prepare_sequential_dataloaders(self, test_size=0.2, batch_size=64):
        X, y, weights = self.create_sliding_window(
            self.df[self.feature_cols].values,
            self.df[self.target_col].values,
            self.df['sample_weight'].values,
            self.window_size
        )
        X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(X, y, weights, test_size=test_size, shuffle=False)
        
        X_train = torch.FloatTensor(X_train)
        y_train = torch.FloatTensor(y_train).unsqueeze(1)
        w_train = torch.FloatTensor(w_train).unsqueeze(1)
        X_test = torch.FloatTensor(X_test)
        y_test = torch.FloatTensor(y_test).unsqueeze(1)
        w_test = torch.FloatTensor(w_test).unsqueeze(1)
        
        train_dataset = TensorDataset(X_train, y_train, w_train)
        test_dataset = TensorDataset(X_test, y_test, w_test)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, test_loader, X_train, y_train, X_test, y_test

    def prepare_tabular_dataloaders(self, test_size=0.2, batch_size=64):
        X = self.df[self.feature_cols].values
        y = self.df[self.target_col].values
        weights = self.df['sample_weight'].values
        
        X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(X, y, weights, test_size=test_size, shuffle=True)
        
        X_train = torch.FloatTensor(X_train)
        y_train = torch.FloatTensor(y_train).unsqueeze(1)
        w_train = torch.FloatTensor(w_train).unsqueeze(1)
        X_test = torch.FloatTensor(X_test)
        y_test = torch.FloatTensor(y_test).unsqueeze(1)
        w_test = torch.FloatTensor(w_test).unsqueeze(1)
        
        train_dataset = TensorDataset(X_train, y_train, w_train)
        test_dataset = TensorDataset(X_test, y_test, w_test)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, test_loader, X_train, y_train, X_test, y_test

    def get_latest_features(self):
        if hasattr(self, '_latest_features') and self._latest_features is not None:
            import torch
            latest_features = self._latest_features
            if len(self.df) >= self.window_size:
                context = self.df[self.feature_cols].iloc[-(self.window_size-1):].values
                latest = np.concatenate([context, latest_features], axis=0)
            else:
                padding = np.zeros((self.window_size - len(self.df) - 1, len(self.feature_cols)))
                latest = np.concatenate([padding, self.df[self.feature_cols].values, latest_features], axis=0)
            return torch.FloatTensor(latest).unsqueeze(0)
        
        latest = self.df[self.feature_cols].iloc[-self.window_size:].values
        import torch
        return torch.FloatTensor(latest).unsqueeze(0)

    def get_latest_tabular_features(self):
        latest = self.df[self.feature_cols].iloc[-1:].values
        return torch.FloatTensor(latest)

    def process_new_data(self, features_dict):
        new_features = {}
        
        if 'Delivery_person_Age' in features_dict:
            new_features['Delivery_person_Age'] = features_dict['Delivery_person_Age']
        else:
            new_features['Delivery_person_Age'] = 30
            
        if 'Delivery_person_Ratings' in features_dict:
            new_features['Delivery_person_Ratings'] = features_dict['Delivery_person_Ratings']
        else:
            new_features['Delivery_person_Ratings'] = 4.5
            
        if 'delivery_distance' in features_dict:
            new_features['Delivery_distance_km'] = features_dict['delivery_distance']
        else:
            new_features['Delivery_distance_km'] = 2.0
            
        if 'Vehicle_condition' in features_dict:
            new_features['Vehicle_condition'] = features_dict['Vehicle_condition']
        else:
            new_features['Vehicle_condition'] = 1
            
        if 'multiple_deliveries' in features_dict:
            new_features['multiple_deliveries'] = features_dict['multiple_deliveries']
        else:
            new_features['multiple_deliveries'] = 0
            
        date = pd.to_datetime(features_dict.get('date', '2024-01-01'))
        new_features['is_weekend'] = int(date.dayofweek >= 5)
        new_features['dayofweek'] = date.dayofweek
        new_features['month'] = date.month
        new_features['hour'] = features_dict.get('hour', 12)
        
        cat_cols_map = {
            'Weatherconditions': 'weather_mode',
            'Road_traffic_density': 'traffic_mode',
            'Type_of_order': 'order_type_mode',
            'Type_of_vehicle': 'vehicle_type_mode',
            'Festival': 'festival_mode',
            'City': 'city_mode'
        }
        
        for orig_col, new_col in cat_cols_map.items():
            if orig_col in features_dict and orig_col in self.label_encoders:
                le = self.label_encoders[orig_col]
                val = str(features_dict[orig_col]).strip()
                if val in le.classes_:
                    new_features[new_col] = le.transform([val])[0]
                else:
                    new_features[new_col] = 0
            else:
                new_features[new_col] = 0
        
        features_df = pd.DataFrame([new_features])
        features_df = features_df.reindex(columns=self.feature_cols, fill_value=0)
        
        numeric_features = [f for f in self.feature_cols if f not in self.categorical_cols]
        features_df[numeric_features] = self.scaler.transform(features_df[numeric_features])
        
        self._latest_features = features_df[self.feature_cols].values
        
        return features_df[self.feature_cols].values

    def get_data_summary(self):
        numeric_features = [
            'Delivery_person_Age', 'Delivery_person_Ratings', 'Delivery_distance_km',
            'Vehicle_condition', 'multiple_deliveries', 'is_weekend', 'dayofweek', 'month', 'hour'
        ]
        categorical_features = [
            'weather_mode', 'traffic_mode', 'order_type_mode', 
            'vehicle_type_mode', 'festival_mode', 'city_mode'
        ]
        
        target_series = self.df[self.target_col]
        
        summary = {
            'total_samples': len(self.df),
            'feature_count': len(self.feature_cols),
            'target_mean': round(target_series.mean(), 2),
            'target_min': round(target_series.min(), 2),
            'target_max': round(target_series.max(), 2),
            'target_median': round(target_series.median(), 2),
            'target_q1': round(target_series.quantile(0.25), 2),
            'missing_rate': round(self.df.isnull().sum().sum() / (self.df.shape[0] * self.df.shape[1]) * 100, 2),
            'numeric_features': [f for f in numeric_features if f in self.feature_cols],
            'categorical_features': [f for f in categorical_features if f in self.feature_cols],
            'rainy_samples': int(self.df['is_rainy'].sum()),
            'peak_hour_samples': int(self.df['is_peak_hour'].sum()),
            'holiday_samples': int(self.df['is_holiday'].sum()),
        }
        
        return summary

    def get_embedding_dimensions(self):
        dims = {}
        cat_cols_map = {
            'Weatherconditions': 'weather_mode',
            'Road_traffic_density': 'traffic_mode',
            'Type_of_order': 'order_type_mode',
            'Type_of_vehicle': 'vehicle_type_mode',
            'Festival': 'festival_mode',
            'City': 'city_mode'
        }
        for orig_col, new_col in cat_cols_map.items():
            if orig_col in self.label_encoders:
                dims[new_col] = len(self.label_encoders[orig_col].classes_)
        return dims

if __name__ == '__main__':
    processor = DataProcessor()
    processor.load_data()
    processor.preprocess()
    processor.create_features()
    processor.normalize_data()
    
    seq_train_loader, seq_test_loader, X_seq_train, y_seq_train, X_seq_test, y_seq_test = processor.prepare_sequential_dataloaders()
    tab_train_loader, tab_test_loader, X_tab_train, y_tab_train, X_tab_test, y_tab_test = processor.prepare_tabular_dataloaders()
    
    print(f"时序训练数据: {X_seq_train.shape}, 时序测试数据: {X_seq_test.shape}")
    print(f"表格训练数据: {X_tab_train.shape}, 表格测试数据: {X_tab_test.shape}")
    print(f"特征列: {processor.feature_cols}")
    print(f"数据摘要: {processor.get_data_summary()}")
    print("数据处理完成！")
