import os, sys, time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
sys.path.insert(0, 'd:/python/waimai')

from data_processor import DataProcessor

t0 = time.time()
p = DataProcessor()
print(f"[{time.time()-t0:.1f}s] Loading data...")
p.load_data()
print(f"[{time.time()-t0:.1f}s] Rows: {len(p.df)}, Cols: {list(p.df.columns[:5])}...")

print(f"[{time.time()-t0:.1f}s] Preprocessing...")
p.preprocess()
print(f"[{time.time()-t0:.1f}s] After preprocess: rows={len(p.df)}, cols={list(p.df.columns)}")

print(f"[{time.time()-t0:.1f}s] Creating features...")
fc, tc = p.create_features()
print(f"[{time.time()-t0:.1f}s] feature_cols={fc}")
print(f"[{time.time()-t0:.1f}s] categorical_cols={p.categorical_cols}")

print(f"[{time.time()-t0:.1f}s] Normalizing...")
p.normalize_data()
print(f"[{time.time()-t0:.1f}s] DONE! input_dim={len(fc)}")
