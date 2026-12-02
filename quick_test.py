import sys, os, time
sys.path.insert(0, 'd:/python/waimai')
os.environ['OPENBLAS_NUM_THREADS'] = '1'

from data_processor import DataProcessor

p = DataProcessor()
print("Loading...")
p.load_data()
print(f"Loaded {len(p.df)} rows")

try:
    p.preprocess()
    print(f"After preprocess: {p.df.shape}, cols={list(p.df.columns)}")
except Exception as e:
    print(f"PREPROCESS ERROR: {e}")
    import traceback; traceback.print_exc()

try:
    fc, tc = p.create_features()
    print(f"feature_cols={fc} ({len(fc)} cols)")
except Exception as e:
    print(f"CREATE_FEATURES ERROR: {e}")
    import traceback; traceback.print_exc()
