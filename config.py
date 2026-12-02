import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
TEMPLATES_DIR = os.path.join(BASE_DIR, 'templates')
STATIC_DIR = os.path.join(BASE_DIR, 'static')

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

DATASET_PATH = os.path.join(DATA_DIR, 'archive (1)', 'train.csv')
TEST_DATASET_PATH = os.path.join(DATA_DIR, 'archive (1)', 'test.csv')

MODEL_CONFIG = {
    'bilstm': {
        'hidden_dim': 128,
        'num_layers': 2,
        'attention_dim': 64,
        'dropout': 0.3,
        'learning_rate': 0.001,
        'weight_decay': 0.001,
        'batch_size': 64,
        'epochs': 50,
        'window_size': 24,
        'patience': 10,
        'factor': 0.5,
        'name': 'Stacked BiLSTM + Attention',
        'description': '双层堆叠双向LSTM + 时序注意力机制',
        'short_name': 'BiLSTM'
    },
    'tcn': {
        'num_channels': [64, 128, 256],
        'kernel_size': 3,
        'dropout': 0.3,
        'learning_rate': 0.001,
        'weight_decay': 0.001,
        'batch_size': 64,
        'epochs': 50,
        'window_size': 24,
        'patience': 10,
        'factor': 0.5,
        'name': 'TCN',
        'description': '时序卷积网络（膨胀卷积）',
        'short_name': 'TCN'
    },
    'mlp': {
        'hidden_dims': [256, 128, 64],
        'dropout': 0.3,
        'learning_rate': 0.001,
        'weight_decay': 0.001,
        'batch_size': 64,
        'epochs': 50,
        'patience': 10,
        'factor': 0.5,
        'name': 'Deep MLP',
        'description': '多层全连接神经网络（基准基线模型）',
        'short_name': 'MLP'
    },
    'tabnet': {
        'n_d': 64,
        'n_a': 64,
        'n_steps': 5,
        'gamma': 1.3,
        'learning_rate': 0.02,
        'weight_decay': 0.001,
        'batch_size': 64,
        'epochs': 50,
        'patience': 10,
        'factor': 0.5,
        'name': 'TabNet',
        'description': '表格专用深度学习模型（带特征注意力机制）',
        'short_name': 'TabNet'
    }
}

PREDICTION_CONFIG = {
    'lead_times': [1, 3, 6],
}

ZHIPU_API_KEY = os.environ.get('ZHIPU_API_KEY', 'eb0490bf51cb4eccb3126020e849bdda.Tr2XXaOQn2MPtwxQ')

FEATURES = {
    'numeric': ['Delivery_person_Age', 'Delivery_person_Ratings',
                'Restaurant_latitude', 'Restaurant_longitude',
                'Delivery_location_latitude', 'Delivery_location_longitude',
                'Vehicle_condition', 'multiple_deliveries'],
    'categorical': ['Weatherconditions', 'Road_traffic_density',
                    'Type_of_order', 'Type_of_vehicle', 'Festival', 'City'],
}

TARGET = 'Time_taken(min)'

COLORS = {
    'primary': '#DB2777',
    'primary_dark': '#BE185D',
    'secondary': '#F472B6',
    'accent': '#FBCFE8',
    'bg_dark': '#4C0519',
    'bg_light': '#FFF1F2',
    'text_dark': '#312E81',
    'text_light': '#6366F1',
    'success': '#10B981',
    'warning': '#F59E0B',
    'error': '#EF4444',
}

CHART_COLORS = {
    'bilstm': '#DB2777',
    'tcn': '#6366F1',
    'mlp': '#F59E0B',
    'tabnet': '#10B981',
    'actual': '#8B5CF6',
}

SAMPLE_WEIGHTS = {
    'rainy': 2.0,
    'peak_hour': 1.5,
    'holiday': 1.8,
    'normal': 1.0,
}

RAINY_CONDITIONS = ['conditions Rain', 'conditions Stormy', 'conditions Thunderstorm', 'conditions Heavy Rain']
PEAK_HOURS = [11, 12, 13, 14, 17, 18, 19, 20]
