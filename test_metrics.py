import pickle
import os

path = os.path.join('d:/python/waimai/models', 'metrics.pkl')
print('File exists:', os.path.exists(path))

with open(path, 'rb') as f:
    m = pickle.load(f)

print('Metrics keys:', list(m.keys()))
print('BiLSTM:', m.get('bilstm', {}))
print('TCN:', m.get('tcn', {}))
print('MLP:', m.get('mlp', {}))
print('TabNet:', m.get('tabnet', {}))