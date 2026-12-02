import torch
import torch.nn as nn
import torch.nn.functional as F
from config import MODEL_CONFIG
from pytorch_tabnet.tab_model import TabNetRegressor

class TimeSeriesAttention(nn.Module):
    def __init__(self, input_dim, attention_dim=64):
        super(TimeSeriesAttention, self).__init__()
        self.W_q = nn.Linear(input_dim, attention_dim)
        self.W_k = nn.Linear(input_dim, attention_dim)
        self.W_v = nn.Linear(input_dim, attention_dim)
        self.fc = nn.Linear(attention_dim, input_dim)
        
    def forward(self, x):
        q = self.W_q(x)
        k = self.W_k(x)
        v = self.W_v(x)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(q.size(-1), dtype=torch.float32))
        attn_weights = F.softmax(scores, dim=-1)
        
        context = torch.matmul(attn_weights, v)
        output = self.fc(context) + x
        
        return output, attn_weights

class StackedBiLSTMWithAttention(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, attention_dim=64, dropout=0.3):
        super(StackedBiLSTMWithAttention, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim * 2
            self.lstm_layers.append(nn.LSTM(
                in_dim,
                hidden_dim,
                num_layers=1,
                bidirectional=True,
                batch_first=True
            ))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim * 2))
        
        self.attention = TimeSeriesAttention(hidden_dim * 2, attention_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, 1)
        
    def forward(self, x):
        lstm_out = x
        
        for i, (lstm, bn) in enumerate(zip(self.lstm_layers, self.batch_norms)):
            lstm_out, _ = lstm(lstm_out)
            lstm_out = lstm_out.transpose(1, 2)
            lstm_out = bn(lstm_out)
            lstm_out = lstm_out.transpose(1, 2)
            if i < self.num_layers - 1:
                lstm_out = F.relu(lstm_out)
        
        attn_out, attn_weights = self.attention(lstm_out)
        attended = attn_out[:, -1, :]
        attended = self.dropout(attended)
        output = self.fc(attended)
        
        return output

class TCN(nn.Module):
    def __init__(self, input_dim, num_channels=[64, 128, 256], kernel_size=3, dropout=0.3):
        super(TCN, self).__init__()
        
        self.tcn_layers = nn.ModuleList()
        in_channels = input_dim
        
        for i, out_channels in enumerate(num_channels):
            dilation = 2 ** i
            padding = (kernel_size - 1) * dilation // 2
            
            self.tcn_layers.append(nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    padding=padding
                ),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.Dropout(dropout)
            ))
            in_channels = out_channels
        
        self.fc = nn.Linear(num_channels[-1], 1)
        
    def forward(self, x):
        x = x.transpose(1, 2)
        
        for layer in self.tcn_layers:
            x = layer(x)
        
        x = x[:, :, -1]
        output = self.fc(x)
        return output

class DeepMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=[256, 128, 64], dropout=0.3):
        super(DeepMLP, self).__init__()
        
        layers = []
        in_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_dim = hidden_dim
        
        layers.append(nn.Linear(hidden_dims[-1], 1))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        if len(x.shape) == 3:
            x = x.reshape(x.size(0), -1)
        return self.network(x)

def build_bilstm_model(input_dim):
    config = MODEL_CONFIG['bilstm']
    model = StackedBiLSTMWithAttention(
        input_dim=input_dim,
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        attention_dim=config['attention_dim'],
        dropout=config['dropout']
    )
    return model

def build_tcn_model(input_dim):
    config = MODEL_CONFIG['tcn']
    model = TCN(
        input_dim=input_dim,
        num_channels=config['num_channels'],
        kernel_size=config['kernel_size'],
        dropout=config['dropout']
    )
    return model

def build_mlp_model(input_dim):
    config = MODEL_CONFIG['mlp']
    model = DeepMLP(
        input_dim=input_dim,
        hidden_dims=config['hidden_dims'],
        dropout=config['dropout']
    )
    return model

def build_tabnet_model(input_dim, cat_dims=None, cat_idxs=None):
    config = MODEL_CONFIG['tabnet']
    
    model = TabNetRegressor(
        n_d=config['n_d'],
        n_a=config['n_a'],
        n_steps=config['n_steps'],
        gamma=config['gamma'],
        cat_idxs=cat_idxs,
        cat_dims=cat_dims,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=config['learning_rate'], weight_decay=config['weight_decay']),
        mask_type='sparsemax'
    )
    
    return model

if __name__ == '__main__':
    input_dim = 15
    seq_len = 24
    
    bilstm_model = build_bilstm_model(input_dim)
    tcn_model = build_tcn_model(input_dim)
    mlp_model = build_mlp_model(input_dim)
    
    test_seq_input = torch.randn(32, seq_len, input_dim)
    test_tab_input = torch.randn(32, input_dim)
    
    bilstm_output = bilstm_model(test_seq_input)
    tcn_output = tcn_model(test_seq_input)
    mlp_output = mlp_model(test_tab_input)
    
    print(f"Stacked BiLSTM + Attention: input {test_seq_input.shape}, output {bilstm_output.shape}")
    print(f"TCN: input {test_seq_input.shape}, output {tcn_output.shape}")
    print(f"Deep MLP: input {test_tab_input.shape}, output {mlp_output.shape}")
    print("Models built successfully!")
