import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from flask import Flask, render_template, request, redirect, url_for, send_file, jsonify
from datetime import datetime, timedelta
import time
import json

app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'output'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

processor = None
bilstm_trainer = None
tcn_trainer = None
mlp_trainer = None
tabnet_model = None
metrics = None
history_manager = None
models_loaded = False
processor_ready = False
APP_START_TIME = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

MODEL_DIR = None
MODEL_CONFIG = None
ZHIPU_API_KEY = None
OUTPUT_DIR = None

from app_logger import logger

def init_processor():
    global processor, history_manager, MODEL_DIR, MODEL_CONFIG, ZHIPU_API_KEY, OUTPUT_DIR, processor_ready
    
    from config import MODEL_DIR as cfg_model_dir, MODEL_CONFIG as cfg_model_config, ZHIPU_API_KEY as cfg_zhipu_key, OUTPUT_DIR as cfg_output_dir
    MODEL_DIR = cfg_model_dir
    MODEL_CONFIG = cfg_model_config
    ZHIPU_API_KEY = cfg_zhipu_key
    OUTPUT_DIR = cfg_output_dir
    
    if processor_ready:
        return
    
    start_time = time.time()
    logger.info("Initializing data processor...", source='init')
    
    try:
        from data_processor import DataProcessor
        from history_manager import HistoryManager
        
        processor = DataProcessor()
        history_manager = HistoryManager()
        
        if processor.load_cached():
            logger.info("Loaded preprocessed data from cache", source='init')
            processor.create_features()
            logger.info(f"Features: {len(processor.feature_cols)} cols", source='init')
            processor.normalize_data()
            logger.info("Normalization done", source='init')
        else:
            logger.info("Loading data from CSV...", source='init')
            processor.load_data()
            logger.info(f"Data loaded: {len(processor.df)} rows", source='init')
            processor.preprocess()
            logger.info("Preprocessing done", source='init')
            processor.create_features()
            logger.info(f"Features: {len(processor.feature_cols)} cols", source='init')
            processor.normalize_data()
            logger.info("Normalization done", source='init')
            processor.save_cache()
            logger.info("Cache saved", source='init')
        
        elapsed = round(time.time() - start_time, 2)
        logger.info(f"Data processor initialized in {elapsed}s", source='init')
        processor_ready = True
    except Exception as e:
        logger.error(f"Failed to init processor: {e}", source='init')
        import traceback
        traceback.print_exc()
        processor_ready = False
        processor = None

def load_models():
    global bilstm_trainer, tcn_trainer, mlp_trainer, tabnet_model, metrics, models_loaded, MODEL_DIR
    if models_loaded:
        return True
    
    init_processor()
    
    start_time = time.time()
    logger.info("Loading models...", source='model')
    
    try:
        import torch
        import pickle
        
        from models import build_bilstm_model, build_tcn_model, build_mlp_model
        from trainer import ModelTrainer
        
        input_dim = len(processor.feature_cols)
        logger.info(f"Building models with input_dim={input_dim}", source='model')
        
        bilstm_model = build_bilstm_model(input_dim)
        tcn_model = build_tcn_model(input_dim)
        mlp_model = build_mlp_model(input_dim)
        
        bilstm_trainer = ModelTrainer(bilstm_model, 'bilstm')
        tcn_trainer = ModelTrainer(tcn_model, 'tcn')
        mlp_trainer = ModelTrainer(mlp_model, 'mlp')
        
        bilstm_loaded = bilstm_trainer.load_model('bilstm_model.pth')
        tcn_loaded = tcn_trainer.load_model('tcn_model.pth')
        mlp_loaded = mlp_trainer.load_model('mlp_model.pth')
        
        logger.info(f"BiLSTM: {'loaded' if bilstm_loaded else 'NOT FOUND'}", source='model')
        logger.info(f"TCN: {'loaded' if tcn_loaded else 'NOT FOUND'}", source='model')
        logger.info(f"MLP: {'loaded' if mlp_loaded else 'NOT FOUND'}", source='model')
        
        tabnet_loaded = False
        tabnet_zip_path = os.path.join(MODEL_DIR, 'tabnet_model.zip')
        if os.path.exists(tabnet_zip_path):
            try:
                from pytorch_tabnet.tab_model import TabNetRegressor
                # TabNet load_model expects a .zip file path directly
                tabnet_model = TabNetRegressor()
                tabnet_model.load_model(tabnet_zip_path)
                tabnet_loaded = True
                logger.info("TabNet loaded from zip", source='model')
            except Exception as e:
                logger.error(f"Failed to load TabNet model: {e}", source='model')
                import traceback
                traceback.print_exc()
                tabnet_model = None
        else:
            logger.warn("TabNet model file not found", source='model')
        
        metrics_path = os.path.join(MODEL_DIR, 'metrics.pkl')
        if os.path.exists(metrics_path):
            with open(metrics_path, 'rb') as f:
                metrics = pickle.load(f)
            logger.info("Metrics loaded", source='model')
        
        elapsed = round(time.time() - start_time, 2)
        
        if bilstm_loaded and tcn_loaded and mlp_loaded:
            models_loaded = True
            logger.info(f"All models loaded successfully in {elapsed}s", source='model')
            logger.update_model_stats(True, elapsed, bilstm_loaded, tcn_loaded, mlp_loaded, tabnet_loaded)
            return True
        else:
            logger.error(f"Model files not found, load time: {elapsed}s", source='model')
            return False
    except Exception as e:
        logger.error(f"Failed to load models: {e}", source='model')
        import traceback
        traceback.print_exc()
        return False

def init_system():
    logger.info("Starting application...", source='app')
    logger.info("Application ready - data and models will be loaded on first use", source='app')
    
    # Warmup: preload models in background thread
    import threading
    def warmup():
        try:
            time.sleep(1)
            logger.info("Warming up models in background...", source='warmup')
            load_models()
            if models_loaded:
                logger.info("Model warmup completed", source='warmup')
            else:
                logger.warn("Model warmup failed - will retry on first request", source='warmup')
        except Exception as e:
            logger.error(f"Warmup error: {e}", source='warmup')
    
    warmup_thread = threading.Thread(target=warmup, daemon=True)
    warmup_thread.start()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    prediction = None
    confidence_info = None
    feature_importance = None
    selected_models = ['bilstm', 'tcn', 'mlp', 'tabnet']
    request_start = time.time()
    
    if request.method == 'POST':
        try:
            logger.info(f"Predict request received, models: {selected_models}", source='predict')
            
            features_dict = {
                'Delivery_person_Age': float(request.form['age']),
                'Delivery_person_Ratings': float(request.form['rating']),
                'delivery_distance': float(request.form['distance']),
                'Vehicle_condition': int(request.form['vehicle_condition']),
                'multiple_deliveries': float(request.form['multiple_deliveries']),
                'date': request.form['date'],
                'hour': int(request.form['hour']),
                'Weatherconditions': request.form['weather'],
                'Road_traffic_density': request.form['traffic'],
                'Type_of_order': request.form['order_type'],
                'Type_of_vehicle': request.form['vehicle_type'],
                'Festival': request.form['festival'],
                'City': request.form['city']
            }
            
            selected_models = request.form.getlist('models')
            if not selected_models:
                selected_models = ['bilstm', 'tcn', 'mlp', 'tabnet']
            
            load_models()
            
            import torch
            import numpy as np
            
            from trainer import calculate_confidence_interval, calculate_feature_importance
            
            features = processor.process_new_data(features_dict)
            features_tensor = processor.get_latest_features()
            # MLP needs [1, 15] - use squeeze then unsqueeze to ensure correct shape
            tab_features = torch.FloatTensor(features.squeeze(0)).unsqueeze(0)
            
            bilstm_time = None
            tcn_time = None
            mlp_time = None
            tabnet_time = None
            
            if 'bilstm' in selected_models:
                bilstm_pred = bilstm_trainer.predict(features_tensor)
                val = float(bilstm_pred[0][0])
                if not np.isnan(val):
                    bilstm_time = max(0, round(val, 1))
            
            if 'tcn' in selected_models:
                tcn_pred = tcn_trainer.predict(features_tensor)
                val = float(tcn_pred[0][0])
                if not np.isnan(val):
                    tcn_time = max(0, round(val, 1))
            
            if 'mlp' in selected_models:
                mlp_pred = mlp_trainer.predict(tab_features.unsqueeze(0))
                val = float(mlp_pred[0][0])
                if not np.isnan(val):
                    mlp_time = max(0, round(val, 1))
            
            if 'tabnet' in selected_models and tabnet_model:
                tabnet_pred = tabnet_model.predict(features).reshape(-1, 1)
                val = float(tabnet_pred[0][0])
                if not np.isnan(val):
                    tabnet_time = max(0, round(val, 1))
            
            times = [t for t in [bilstm_time, tcn_time, mlp_time, tabnet_time] if t is not None]
            avg_time = round(sum(times) / len(times), 1) if times else None
            
            confidence_info = {}
            if times:
                ci = calculate_confidence_interval(np.array(times))
                confidence_info['avg_ci'] = {
                    'lower': round(avg_time - ci['margin'], 1),
                    'upper': round(avg_time + ci['margin'], 1),
                    'std_dev': ci['std_dev']
                }
            
            feature_importance = []
            
            prediction = {
                'bilstm_time': bilstm_time,
                'tcn_time': tcn_time,
                'mlp_time': mlp_time,
                'tabnet_time': tabnet_time,
                'avg_time': avg_time,
                'features': features_dict
            }
            
            if history_manager:
                history_manager.save_prediction(
                    features_dict, 
                    bilstm_time, 
                    tcn_time,
                    mlp_time,
                    tabnet_time,
                    avg_time, 
                    confidence_info,
                    feature_importance,
                    pred_type='single',
                    models_used=','.join(selected_models)
                )
                
            elapsed = round(time.time() - request_start, 2)
            logger.info(f"Predict request completed in {elapsed}s, avg_time={avg_time}", source='predict')
            logger.record_request('/predict', elapsed)
            
        except Exception as e:
            elapsed = round(time.time() - request_start, 2)
            logger.error(f"Prediction error: {e}, time={elapsed}s", source='predict')
    
    weather_options = ['conditions Sunny', 'conditions Cloudy', 'conditions Stormy', 'conditions Fog', 'conditions Sandstorms', 'conditions Windy']
    traffic_options = ['Low ', 'Medium ', 'High ', 'Jam ']
    order_type_options = ['Meal', 'Snack', 'Drinks', 'Buffet']
    vehicle_type_options = ['motorcycle', 'scooter', 'electric_scooter']
    city_options = ['Urban', 'Metropolitian', 'Semi-Urban']
    
    return render_template('predict.html', 
                          prediction=prediction,
                          confidence_info=confidence_info,
                          feature_importance=feature_importance,
                          weather_options=weather_options,
                          traffic_options=traffic_options,
                          order_type_options=order_type_options,
                          vehicle_type_options=vehicle_type_options,
                          city_options=city_options,
                          selected_models=selected_models)

@app.route('/what_if', methods=['POST'])
def what_if():
    request_start = time.time()
    try:
        features_dict = {
            'Delivery_person_Age': float(request.form.get('age', 30)),
            'Delivery_person_Ratings': float(request.form.get('rating', 4.5)),
            'delivery_distance': float(request.form.get('distance', 2.5)),
            'Vehicle_condition': int(request.form.get('vehicle_condition', 1)),
            'multiple_deliveries': float(request.form.get('multiple_deliveries', 0)),
            'date': request.form.get('date', '2024-01-01'),
            'hour': int(request.form.get('hour', 12)),
            'Weatherconditions': request.form.get('weather', 'conditions Sunny'),
            'Road_traffic_density': request.form.get('traffic', 'Medium '),
            'Type_of_order': request.form.get('order_type', 'Meal'),
            'Type_of_vehicle': request.form.get('vehicle_type', 'motorcycle'),
            'Festival': request.form.get('festival', 'No'),
            'City': request.form.get('city', 'Urban')
        }
        
        load_models()
        
        import torch
        import numpy as np
        from trainer import calculate_confidence_interval
        
        features = processor.process_new_data(features_dict)
        # Use the same feature processing as predict route
        features_tensor = processor.get_latest_features()
        tab_features = torch.FloatTensor(features.squeeze(0)).unsqueeze(0)  # [1, 15] for MLP
        
        bilstm_pred = bilstm_trainer.predict(features_tensor)
        tcn_pred = tcn_trainer.predict(features_tensor)
        mlp_pred = mlp_trainer.predict(tab_features)
        
        bilstm_val = float(bilstm_pred[0][0])
        tcn_val = float(tcn_pred[0][0])
        mlp_val = float(mlp_pred[0][0])
        
        bilstm_time = max(0, round(bilstm_val, 1)) if not np.isnan(bilstm_val) else None
        tcn_time = max(0, round(tcn_val, 1)) if not np.isnan(tcn_val) else None
        mlp_time = max(0, round(mlp_val, 1)) if not np.isnan(mlp_val) else None
        
        tabnet_time = None
        if tabnet_model:
            tabnet_pred = tabnet_model.predict(features).reshape(-1, 1)
            tabnet_val = float(tabnet_pred[0][0])
            if not np.isnan(tabnet_val):
                tabnet_time = max(0, round(tabnet_val, 1))
        
        times = [t for t in [bilstm_time, tcn_time, mlp_time, tabnet_time] if t is not None]
        avg_time = round(sum(times) / len(times), 1) if times else None
        
        ci = calculate_confidence_interval(np.array(times)) if times else {'margin': 0, 'std_dev': 0}
        
        result = {
            'success': True,
            'bilstm_time': bilstm_time,
            'tcn_time': tcn_time,
            'mlp_time': mlp_time,
            'tabnet_time': tabnet_time,
            'avg_time': avg_time,
            'confidence': {
                'lower': round(avg_time - ci['margin'], 1),
                'upper': round(avg_time + ci['margin'], 1),
                'std_dev': ci['std_dev']
            }
        }
        
        elapsed = round(time.time() - request_start, 2)
        logger.info(f"What-if request completed in {elapsed}s, avg_time={avg_time}", source='what_if')
        logger.record_request('/what_if', elapsed)
    except Exception as e:
        elapsed = round(time.time() - request_start, 2)
        logger.error(f"What-if error: {e}, time={elapsed}s", source='what_if')
        result = {'success': False, 'error': str(e)}
    
    return json.dumps(result)

@app.route('/batch', methods=['GET', 'POST'])
def batch():
    predictions = []
    download_link = None
    selected_models = ['bilstm', 'tcn', 'mlp', 'tabnet']
    total_samples = 0
    
    if request.method == 'POST':
        batch_start = time.time()
        try:
            import pandas as pd
            import numpy as np
            
            file = request.files['file']
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            
            df = pd.read_csv(filepath)
            
            # 自动映射列名（支持 raw_order_records.csv 格式）
            column_mapping = {
                'customer_age': 'Delivery_person_Age',
                'delivery_partner_rating': 'Delivery_person_Ratings',
                'delivery_distance_km': 'Delivery_distance_km',
                'order_date': 'Order_Date',
                'restaurant_type': 'Type_of_order',
                'payment_method': 'Festival',  # 用支付方式作为节日标记的替代
                'order_status': 'City',  # 用订单状态作为城市的替代
            }
            
            # 检查是否需要列名映射
            if 'Delivery_person_Age' not in df.columns and 'customer_age' in df.columns:
                logger.info(f"Mapping columns: {list(column_mapping.keys())} -> {list(column_mapping.values())}", source='batch')
                df = df.rename(columns=column_mapping)
            
            # 添加缺失列的默认值
            default_values = {
                'Delivery_person_Age': 30,
                'Delivery_person_Ratings': 4.5,
                'Vehicle_condition': 1,
                'multiple_deliveries': 0,
                'hour': 12,
                'Weatherconditions': 'conditions Sunny',
                'Road_traffic_density': 'Medium ',
                'Type_of_order': 'Meal',
                'Type_of_vehicle': 'motorcycle',
                'Festival': 'No',
                'City': 'Urban'
            }
            
            for col, default_val in default_values.items():
                if col not in df.columns:
                    df[col] = default_val
                    logger.info(f"Added default column: {col} = {default_val}", source='batch')
            
            selected_models = request.form.getlist('models')
            if not selected_models:
                selected_models = ['bilstm', 'tcn', 'mlp', 'tabnet']
            
            load_models()
            
            import torch
            
            # Batch process all rows at once for speed
            n_rows = len(df)
            logger.info(f"Batch prediction: processing {n_rows} rows", source='batch')
            
            # Pre-process all features at once
            all_features = []
            all_tab_features = []
            row_metadata = []
            
            for idx, row in df.iterrows():
                features_dict = {
                    'Delivery_person_Age': float(row.get('Delivery_person_Age', 30)),
                    'Delivery_person_Ratings': float(row.get('Delivery_person_Ratings', 4.5)),
                    'delivery_distance': float(row.get('Delivery_distance_km', 2)),
                    'Vehicle_condition': int(row.get('Vehicle_condition', 1)),
                    'multiple_deliveries': float(row.get('multiple_deliveries', 0)),
                    'date': str(row.get('Order_Date', '2024-01-01')),
                    'hour': int(row.get('hour', 12)),
                    'Weatherconditions': str(row.get('Weatherconditions', 'conditions Sunny')).strip(),
                    'Road_traffic_density': str(row.get('Road_traffic_density', 'Medium ')).strip(),
                    'Type_of_order': str(row.get('Type_of_order', 'Meal')).strip(),
                    'Type_of_vehicle': str(row.get('Type_of_vehicle', 'motorcycle')).strip(),
                    'Festival': str(row.get('Festival', 'No')).strip(),
                    'City': str(row.get('City', 'Urban')).strip()
                }
                
                features = processor.process_new_data(features_dict)
                features_tensor = processor.get_latest_features()
                # Keep 2D [1, features] for proper batch concatenation
                tab_features = torch.FloatTensor(features)  # [1, 15]
                
                all_features.append(features_tensor)
                all_tab_features.append(tab_features)
                row_metadata.append({
                    'ID': row.get('ID', ''),
                    'date': features_dict['date'],
                    'hour': features_dict['hour'],
                    'weather': features_dict['Weatherconditions'],
                    'traffic': features_dict['Road_traffic_density']
                })
            
            # Stack all features for batch prediction
            seq_features_batch = torch.cat(all_features, dim=0)  # [N, window, features]
            tab_features_batch = torch.cat(all_tab_features, dim=0)  # [N, features]
            
            # Batch predict all models at once
            bilstm_times = [None] * n_rows
            tcn_times = [None] * n_rows
            mlp_times = [None] * n_rows
            tabnet_times = [None] * n_rows
            
            if 'bilstm' in selected_models:
                bilstm_preds = bilstm_trainer.predict(seq_features_batch)
                bilstm_times = [max(0, round(float(p[0]), 1)) if not np.isnan(float(p[0])) else None for p in bilstm_preds]
            
            if 'tcn' in selected_models:
                tcn_preds = tcn_trainer.predict(seq_features_batch)
                tcn_times = [max(0, round(float(p[0]), 1)) if not np.isnan(float(p[0])) else None for p in tcn_preds]
            
            if 'mlp' in selected_models:
                mlp_preds = mlp_trainer.predict(tab_features_batch)
                mlp_times = [max(0, round(float(p[0]), 1)) if not np.isnan(float(p[0])) else None for p in mlp_preds]
            
            if 'tabnet' in selected_models and tabnet_model:
                tabnet_preds = tabnet_model.predict(tab_features_batch.numpy()).reshape(-1, 1)
                tabnet_times = [max(0, round(float(p[0]), 1)) if not np.isnan(float(p[0])) else None for p in tabnet_preds]
            
            # Build results
            results = []
            for i in range(n_rows):
                times = [t for t in [bilstm_times[i], tcn_times[i], mlp_times[i], tabnet_times[i]] if t is not None]
                avg_time = round(sum(times) / len(times), 1) if times else None
                
                results.append({
                    'ID': row_metadata[i]['ID'],
                    'date': row_metadata[i]['date'],
                    'hour': row_metadata[i]['hour'],
                    'weather': row_metadata[i]['weather'],
                    'traffic': row_metadata[i]['traffic'],
                    'bilstm_time': bilstm_times[i],
                    'tcn_time': tcn_times[i],
                    'mlp_time': mlp_times[i],
                    'tabnet_time': tabnet_times[i],
                    'avg_time': avg_time
                })
            
            total_samples = len(results)
            predictions = results[:50]
            
            output_df = pd.DataFrame(results)
            output_path = os.path.join(OUTPUT_DIR, 'batch_prediction.xlsx')
            output_df.to_excel(output_path, index=False)
            
            download_link = url_for('download_file', filename='batch_prediction.xlsx')
            
            elapsed = round(time.time() - batch_start, 2)
            logger.info(f"Batch prediction completed: {total_samples} rows in {elapsed}s", source='batch')
            logger.record_request('/batch', elapsed)
            
        except Exception as e:
            print(f"Batch prediction error: {e}")
            import traceback
            traceback.print_exc()
    
    return render_template('batch.html', predictions=predictions, download_link=download_link, total_samples=total_samples, selected_models=selected_models)

@app.route('/download/<filename>')
def download_file(filename):
    return send_file(os.path.join(OUTPUT_DIR, filename), as_attachment=True)

@app.route('/history')
def history():
    page = int(request.args.get('page', 1))
    per_page = 10
    offset = (page - 1) * per_page
    
    history_list = []
    total_count = 0
    if history_manager:
        history_list = history_manager.get_history(limit=per_page, offset=offset)
        total_count = history_manager.get_total_count()
    
    total_pages = (total_count + per_page - 1) // per_page
    
    return render_template('history.html', 
                          history=history_list,
                          page=page,
                          total_pages=total_pages,
                          total_count=total_count,
                          per_page=per_page)

@app.route('/history/<int:pred_id>')
def history_detail(pred_id):
    record = None
    if history_manager:
        record = history_manager.get_by_id(pred_id)
    
    return render_template('history_detail.html', record=record)

@app.route('/history/delete/<int:pred_id>', methods=['POST'])
def delete_history(pred_id):
    if history_manager:
        history_manager.delete_prediction(pred_id)
    
    return redirect(url_for('history'))

@app.route('/history/clear', methods=['POST'])
def clear_history():
    if history_manager:
        history_manager.clear_all()
    
    return redirect(url_for('history'))

@app.route('/compare')
def compare():
    global metrics, MODEL_DIR
    
    if MODEL_DIR is None:
        from config import MODEL_DIR as cfg_model_dir
        MODEL_DIR = cfg_model_dir
    
    if metrics is None:
        import pickle
        metrics_path = os.path.join(MODEL_DIR, 'metrics.pkl')
        if os.path.exists(metrics_path):
            with open(metrics_path, 'rb') as f:
                metrics = pickle.load(f)
    
    # 转换 numpy 类型为原生 Python 类型
    if metrics:
        import numpy as np
        def convert_numpy(obj):
            if isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(i) for i in obj]
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        metrics = convert_numpy(metrics)
    
    trained = metrics is not None
    return render_template('compare.html', metrics=metrics, trained=trained)

@app.route('/dashboard')
def dashboard():
    init_processor()
    data_summary = processor.get_data_summary() if processor else None
    return render_template('dashboard.html', data_summary=data_summary)

@app.route('/ai_advice', methods=['GET', 'POST'])
def ai_advice():
    global ZHIPU_API_KEY
    
    if ZHIPU_API_KEY is None:
        from config import ZHIPU_API_KEY as cfg_zhipu_key
        ZHIPU_API_KEY = cfg_zhipu_key
    
    advice = None
    api_configured = bool(ZHIPU_API_KEY)
    
    if request.method == 'POST':
        try:
            bilstm_mae = float(request.form.get('bilstm_mae', '5.2'))
            tcn_mae = float(request.form.get('tcn_mae', '4.8'))
            mlp_mae = float(request.form.get('mlp_mae', '6.0'))
            tabnet_mae = float(request.form.get('tabnet_mae', '5.5'))
            
            bilstm_r2 = float(request.form.get('bilstm_r2', '0.78'))
            tcn_r2 = float(request.form.get('tcn_r2', '0.83'))
            mlp_r2 = float(request.form.get('mlp_r2', '0.70'))
            tabnet_r2 = float(request.form.get('tabnet_r2', '0.75'))
            
            error_details = request.form.get('error_details', '')
            dataset_info = request.form.get('dataset_info', '')
            advice_type = request.form.get('advice_type', 'model')
            role = request.form.get('role', 'rider')
            
            input_metrics = {
                "BiLSTM": {"MAE": bilstm_mae, "R2": bilstm_r2},
                "TCN": {"MAE": tcn_mae, "R2": tcn_r2},
                "MLP": {"MAE": mlp_mae, "R2": mlp_r2},
                "TabNet": {"MAE": tabnet_mae, "R2": tabnet_r2}
            }
            
            if not api_configured:
                advice = "<p><strong>⚠️ API未配置</strong></p><p>请在config.py中配置AI服务API Key。</p>"
            else:
                from llm_integrator import LLMAnalyzer
                analyzer = LLMAnalyzer(api_key=ZHIPU_API_KEY)
                
                if role in ['rider', 'merchant', 'other']:
                    advice = analyzer.get_role_based_advice(role, input_metrics, error_details, dataset_info, advice_type)
                elif advice_type == 'model':
                    advice = analyzer.get_model_optimization_suggestions(input_metrics, error_details, dataset_info)
                elif advice_type == 'competition':
                    project_info = f"Dataset: {dataset_info}\nMetrics: {input_metrics}\nIssues: {error_details}"
                    advice = analyzer.get_competition_suggestions(project_info)
                elif advice_type == 'deployment':
                    model_info = "多模型配送时长预测系统：Stacked BiLSTM + Attention, TCN, Deep MLP, TabNet"
                    performance_data = f"Metrics: {input_metrics}\nIssues: {error_details}"
                    advice = analyzer.get_deployment_suggestions(model_info, performance_data)
                else:
                    project_info = f"Dataset: {dataset_info}\nIssues: {error_details}"
                    advice = analyzer.get_comprehensive_analysis(input_metrics, error_details, dataset_info, project_info)
                
                if advice:
                    advice = advice.replace('\n', '<br>')
                else:
                    advice = "<p><strong>⚠️ AI返回结果为空</strong></p>"
        
        except ValueError as e:
            advice = f"<p><strong>⚠️ 输入格式错误</strong></p><p>{str(e)}</p>"
        except Exception as e:
            advice = f"<p><strong>⚠️ 系统错误</strong></p><p>{str(e)}</p>"
            print(f"AI advice error: {e}")
    
    return render_template('ai_advice.html', advice=advice, api_configured=api_configured)

@app.route('/logs')
def logs():
    init_processor()
    stats = logger.get_stats()
    logs_list = stats['recent_logs']
    processor_status = processor_ready
    
    return render_template('logs.html', 
                          stats=stats,
                          logs=logs_list,
                          processor_status=processor_status,
                          startup_time=APP_START_TIME)

@app.route('/api/logs')
def api_logs():
    stats = logger.get_stats()
    return jsonify({
        'logs': stats['recent_logs'],
        'stats': stats['request_stats'],
        'model_stats': stats['model_stats']
    })

if __name__ == '__main__':
    init_system()
    app.run(debug=False, host='0.0.0.0', port=5000)
