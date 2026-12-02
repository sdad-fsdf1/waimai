import time, os, sys
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
sys.path.insert(0, 'd:/python/waimai')

start = time.time()

print(f"[{time.time()-start:.1f}s] Importing config...")
from config import MODEL_DIR, MODEL_CONFIG
print(f"[{time.time()-start:.1f}s] MODEL_DIR={MODEL_DIR}")

print(f"[{time.time()-start:.1f}s] Importing DataProcessor...")
from data_processor import DataProcessor
print(f"[{time.time()-start:.1f}s] Creating processor...")
processor = DataProcessor()
print(f"[{time.time()-start:.1f}s] Loading data...")
processor.load_data()
print(f"[{time.time()-start:.1f}s] Data loaded. feature_cols={len(processor.feature_cols)}")

print(f"[{time.time()-start:.1f}s] Importing models...")
from models import build_bilstm_model, build_tcn_model, build_mlp_model
from trainer import ModelTrainer
import torch

input_dim = len(processor.feature_cols)
print(f"[{time.time()-start:.1f}s] Building BiLSTM...")
bilstm_model = build_bilstm_model(input_dim)
print(f"[{time.time()-start:.1f}s] Building TCN...")
tcn_model = build_tcn_model(input_dim)
print(f"[{time.time()-start:.1f}s] Building MLP...")
mlp_model = build_mlp_model(input_dim)

print(f"[{time.time()-start:.1f}s] Creating trainers...")
bilstm_trainer = ModelTrainer(bilstm_model, 'bilstm')
tcn_trainer = ModelTrainer(tcn_model, 'tcn')
mlp_trainer = ModelTrainer(mlp_model, 'mlp')

print(f"[{time.time()-start:.1f}s] Loading BiLSTM weights...")
bilstm_trainer.load_model('bilstm_model.pth')
print(f"[{time.time()-start:.1f}s] Loading TCN weights...")
tcn_trainer.load_model('tcn_model.pth')
print(f"[{time.time()-start:.1f}s] Loading MLP weights...")
mlp_trainer.load_model('mlp_model.pth')

print(f"[{time.time()-start:.1f}s] ALL MODELS LOADED!")

print(f"[{time.time()-start:.1f}s] Testing prediction...")
features = processor.get_latest_features()
print(f"[{time.time()-start:.1f}s] Features shape: {features.shape}")
pred = bilstm_trainer.predict(features)
print(f"[{time.time()-start:.1f}s] BiLSTM prediction: {pred}")
