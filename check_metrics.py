import pickle, json, sys
sys.stdout.reconfigure(encoding='utf-8')

with open(r'd:\python\waimai\models\metrics.pkl', 'rb') as f:
    m = pickle.load(f)

print("=== Model Performance ===\n")

for model_name in ['bilstm', 'tcn', 'mlp', 'tabnet']:
    if model_name in m and m[model_name]:
        d = m[model_name]
        print(f"[{model_name.upper()}]")
        print(f"  MAE:  {d['MAE']:.4f}")
        print(f"  MSE:  {d['MSE']:.4f}")
        print(f"  RMSE: {d['RMSE']:.4f}")
        print(f"  R2:   {d['R2']:.4f}")
        print()

models_data = {k: v for k, v in m.items() if v and isinstance(v, dict) and 'R2' in v}
if models_data:
    best_mae = min(models_data, key=lambda x: models_data[x]['MAE'])
    best_r2 = max(models_data, key=lambda x: models_data[x]['R2'])
    best_rmse = min(models_data, key=lambda x: models_data[x]['RMSE'])
    
    print("=== Rankings ===")
    print(f"  Best MAE:  {best_mae.upper()} ({models_data[best_mae]['MAE']:.4f})")
    print(f"  Best R2:   {best_r2.upper()} ({models_data[best_r2]['R2']:.4f})")
    print(f"  Best RMSE: {best_rmse.upper()} ({models_data[best_rmse]['RMSE']:.4f})")

if 'feature_importance' in m and m['feature_importance']:
    print("\n=== Top 5 Features ===")
    for item in m['feature_importance'][:5]:
        print(f"  {item['feature']}: {item['importance']:.4f}")
