import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from config import MODEL_DIR, MODEL_CONFIG, CHART_COLORS
import pickle

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class EarlyStopping:
    def __init__(self, patience=10, factor=0.5, min_lr=1e-7):
        self.patience = patience
        self.factor = factor
        self.min_lr = min_lr
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False
        self.best_model_state = None
    
    def __call__(self, val_loss, model, optimizer):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
            self.best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        if self.early_stop and optimizer.param_groups[0]['lr'] > self.min_lr:
            for param_group in optimizer.param_groups:
                param_group['lr'] *= self.factor
            self.counter = 0
            self.early_stop = False
            print(f"Learning rate reduced to {optimizer.param_groups[0]['lr']:.6f}")
        
        return self.early_stop

class ModelTrainer:
    def __init__(self, model, model_name='model'):
        self.model = model
        self.model_name = model_name
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.criterion = nn.MSELoss(reduction='none')
        self.train_losses = []
        self.val_losses = []
        
    def train(self, train_loader, val_loader, epochs=100, learning_rate=0.001, weight_decay=0.001, patience=10, factor=0.5):
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=patience//2, factor=factor)
        early_stopping = EarlyStopping(patience=patience, factor=factor)
        
        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            total_weights = 0.0
            
            for inputs, targets, weights in train_loader:
                inputs, targets, weights = inputs.to(self.device), targets.to(self.device), weights.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                weighted_loss = (loss * weights).mean()
                weighted_loss.backward()
                optimizer.step()
                
                train_loss += weighted_loss.item() * inputs.size(0)
                total_weights += weights.sum().item()
            
            train_loss /= len(train_loader.dataset)
            self.train_losses.append(train_loss)
            
            val_loss = self.evaluate(val_loader)
            self.val_losses.append(val_loss)
            
            scheduler.step(val_loss)
            stop = early_stopping(val_loss, self.model, optimizer)
            
            if (epoch + 1) % 10 == 0:
                print(f'{self.model_name} - Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
            
            if stop and optimizer.param_groups[0]['lr'] <= 1e-7:
                print(f'{self.model_name} - Early stopping at epoch {epoch+1}')
                break
        
        if early_stopping.best_model_state:
            self.model.load_state_dict(early_stopping.best_model_state)
        
        return self.train_losses, self.val_losses
    
    def evaluate(self, dataloader):
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for inputs, targets, weights in dataloader:
                inputs, targets, weights = inputs.to(self.device), targets.to(self.device), weights.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                weighted_loss = (loss * weights).mean()
                total_loss += weighted_loss.item() * inputs.size(0)
        
        return total_loss / len(dataloader.dataset)
    
    def predict(self, X):
        self.model.eval()
        X = X.to(self.device)
        
        with torch.no_grad():
            predictions = self.model(X)
        
        return predictions.cpu().numpy()
    
    def save_model(self, filename=None):
        if filename is None:
            filename = f'{self.model_name}_model.pth'
        
        filepath = os.path.join(MODEL_DIR, filename)
        torch.save(self.model.state_dict(), filepath)
        print(f'Model saved to: {filepath}')
        
    def load_model(self, filename=None):
        if filename is None:
            filename = f'{self.model_name}_model.pth'
        
        filepath = os.path.join(MODEL_DIR, filename)
        
        if os.path.exists(filepath):
            self.model.load_state_dict(torch.load(filepath, map_location=self.device))
            print(f'Model loaded from: {filepath}')
            return True
        return False
    
    def plot_loss_curve(self, save_path=None):
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label='Train Loss', color=CHART_COLORS[self.model_name])
        plt.plot(self.val_losses, label='Validation Loss', color=CHART_COLORS[self.model_name], linestyle='--')
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.title(f'{MODEL_CONFIG[self.model_name]["name"]} Training Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()

def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    return {
        'MAE': round(mae, 4),
        'MSE': round(mse, 4),
        'RMSE': round(rmse, 4),
        'R2': round(r2, 4)
    }

def calculate_confidence_interval(predictions, y_true=None, confidence=0.95):
    if y_true is not None:
        residuals = y_true - predictions.flatten()
        std_dev = np.std(residuals)
    else:
        std_dev = np.std(predictions)
    
    from scipy import stats
    n = len(predictions) if hasattr(predictions, '__len__') else 1000
    
    if n <= 1 or std_dev == 0:
        return {
            'margin': 0.0,
            'std_dev': round(float(std_dev), 2)
        }
    
    se = std_dev / np.sqrt(n)
    margin = stats.t.ppf((1 + confidence) / 2, df=n-1) * se
    
    return {
        'margin': round(float(margin), 2),
        'std_dev': round(float(std_dev), 2)
    }

def calculate_feature_importance(model, X, feature_names, top_n=3):
    if hasattr(model, 'network') and len(model.network) > 0:
        first_layer = model.network[0]
        if hasattr(first_layer, 'weight'):
            weights = first_layer.weight.detach().cpu().numpy()
            importance = []
            for i, name in enumerate(feature_names):
                if i < weights.shape[1]:
                    importance.append({'feature': name, 'importance': np.mean(np.abs(weights[:, i]))})
            importance.sort(key=lambda x: x['importance'], reverse=True)
            return importance[:top_n]
    elif hasattr(model, 'fc'):
        weights = model.fc.weight.detach().cpu().numpy().flatten()
        importance = []
        for i, name in enumerate(feature_names):
            if i < len(weights):
                importance.append({'feature': name, 'importance': abs(weights[i])})
        importance.sort(key=lambda x: x['importance'], reverse=True)
        return importance[:top_n]
    return None

def plot_scatter_comparison(y_true_seq, y_true_tab, preds_dict, save_path):
    plt.figure(figsize=(12, 10))
    
    markers = ['o', 's', '^', 'D']
    seq_models = ['bilstm', 'tcn']
    tab_models = ['mlp', 'tabnet']
    
    for i, (model_name, preds) in enumerate(preds_dict.items()):
        if model_name in seq_models:
            y_true = y_true_seq
        else:
            y_true = y_true_tab
        if len(y_true) == len(preds):
            plt.scatter(y_true, preds, alpha=0.4, label=MODEL_CONFIG[model_name]['short_name'], 
                       color=CHART_COLORS[model_name], s=40, marker=markers[i])
    
    all_vals = [np.max(y_true_seq)] + [np.max(y_true_tab)]
    for preds in preds_dict.values():
        all_vals.append(np.max(preds))
    max_val = max(all_vals) * 1.1
    
    plt.plot([0, max_val], [0, max_val], 'k--', label='Perfect Prediction', linewidth=2)
    
    plt.xlabel('Actual Delivery Time (min)')
    plt.ylabel('Predicted Delivery Time (min)')
    plt.title('Predicted vs Actual Delivery Time')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_radar_comparison(metrics_dict, save_path):
    labels = ['MAE', 'MSE', 'RMSE', 'R2']
    
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    
    plt.figure(figsize=(10, 10))
    ax = plt.subplot(111, polar=True)
    
    for model_name, metrics in metrics_dict.items():
        values = [metrics['MAE'], metrics['MSE'], metrics['RMSE'], metrics['R2']]
        values_norm = [v / max(values[i], 1) if i < 3 else v for i, v in enumerate(values)]
        values_norm += values_norm[:1]
        
        ax.plot(angles, values_norm, 'o-', linewidth=2, label=MODEL_CONFIG[model_name]['short_name'], 
               color=CHART_COLORS[model_name])
        ax.fill(angles, values_norm, alpha=0.1, color=CHART_COLORS[model_name])
    
    ax.set_thetagrids(np.degrees(angles[:-1]), labels)
    ax.set_title('Model Performance Comparison')
    ax.legend()
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_residual_histogram(y_true_seq, y_true_tab, preds_dict, save_path):
    plt.figure(figsize=(12, 6))
    
    seq_models = ['bilstm', 'tcn']
    
    for model_name, preds in preds_dict.items():
        if model_name in seq_models:
            y_true = y_true_seq
        else:
            y_true = y_true_tab
        if len(y_true) == len(preds):
            residuals = y_true - preds.flatten()
            plt.hist(residuals, bins=50, alpha=0.35, label=MODEL_CONFIG[model_name]['short_name'], 
                    color=CHART_COLORS[model_name])
    
    plt.xlabel('Residual (Actual - Predicted)')
    plt.ylabel('Frequency')
    plt.title('Residual Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_metric_bar_chart(metrics_dict, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    error_labels = ['MAE', 'MSE']
    fit_labels = ['RMSE', 'R2']
    
    x_error = np.arange(len(error_labels))
    x_fit = np.arange(len(fit_labels))
    width = 0.2
    
    models = list(metrics_dict.keys())
    
    for i, model_name in enumerate(models):
        error_values = [metrics_dict[model_name]['MAE'], metrics_dict[model_name]['MSE']]
        fit_values = [metrics_dict[model_name]['RMSE'], metrics_dict[model_name]['R2']]
        
        axes[0].bar(x_error + i*width, error_values, width, label=MODEL_CONFIG[model_name]['short_name'], 
                   color=CHART_COLORS[model_name])
        axes[1].bar(x_fit + i*width, fit_values, width, label=MODEL_CONFIG[model_name]['short_name'], 
                   color=CHART_COLORS[model_name])
    
    axes[0].set_xlabel('Error Metrics')
    axes[0].set_ylabel('Value (lower is better)')
    axes[0].set_title('Model Error Comparison')
    axes[0].set_xticks(x_error + width*1.5)
    axes[0].set_xticklabels(error_labels)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    
    axes[1].set_xlabel('Fit Metrics')
    axes[1].set_ylabel('Value')
    axes[1].set_title('Model Fit Comparison')
    axes[1].set_xticks(x_fit + width*1.5)
    axes[1].set_xticklabels(fit_labels)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_feature_importance(feature_importance, save_path):
    if feature_importance is None:
        return
    
    features = [item['feature'] for item in feature_importance]
    importance = [item['importance'] for item in feature_importance]
    
    plt.figure(figsize=(10, 6))
    plt.barh(features, importance, color=CHART_COLORS['tabnet'])
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.title('TabNet Feature Importance')
    plt.grid(True, alpha=0.3, axis='x')
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def train_models(data_processor):
    from models import build_bilstm_model, build_tcn_model, build_mlp_model, build_tabnet_model
    
    seq_train_loader, seq_test_loader, X_seq_train, y_seq_train, X_seq_test, y_seq_test = data_processor.prepare_sequential_dataloaders(
        batch_size=MODEL_CONFIG['bilstm']['batch_size']
    )
    tab_train_loader, tab_test_loader, X_tab_train, y_tab_train, X_tab_test, y_tab_test = data_processor.prepare_tabular_dataloaders(
        batch_size=MODEL_CONFIG['mlp']['batch_size']
    )
    
    input_dim = len(data_processor.feature_cols)
    
    bilstm_model = build_bilstm_model(input_dim)
    tcn_model = build_tcn_model(input_dim)
    mlp_model = build_mlp_model(input_dim)
    
    bilstm_trainer = ModelTrainer(bilstm_model, 'bilstm')
    tcn_trainer = ModelTrainer(tcn_model, 'tcn')
    mlp_trainer = ModelTrainer(mlp_model, 'mlp')
    
    print("="*50)
    print("Training Stacked BiLSTM + Attention model...")
    print("="*50)
    bilstm_train_losses, bilstm_val_losses = bilstm_trainer.train(
        seq_train_loader, seq_test_loader,
        epochs=MODEL_CONFIG['bilstm']['epochs'],
        learning_rate=MODEL_CONFIG['bilstm']['learning_rate'],
        weight_decay=MODEL_CONFIG['bilstm']['weight_decay'],
        patience=MODEL_CONFIG['bilstm']['patience'],
        factor=MODEL_CONFIG['bilstm']['factor']
    )
    bilstm_trainer.save_model('bilstm_model.pth')
    
    print("\n" + "="*50)
    print("Training TCN model...")
    print("="*50)
    tcn_train_losses, tcn_val_losses = tcn_trainer.train(
        seq_train_loader, seq_test_loader,
        epochs=MODEL_CONFIG['tcn']['epochs'],
        learning_rate=MODEL_CONFIG['tcn']['learning_rate'],
        weight_decay=MODEL_CONFIG['tcn']['weight_decay'],
        patience=MODEL_CONFIG['tcn']['patience'],
        factor=MODEL_CONFIG['tcn']['factor']
    )
    tcn_trainer.save_model('tcn_model.pth')
    
    print("\n" + "="*50)
    print("Training Deep MLP model...")
    print("="*50)
    mlp_train_losses, mlp_val_losses = mlp_trainer.train(
        tab_train_loader, tab_test_loader,
        epochs=MODEL_CONFIG['mlp']['epochs'],
        learning_rate=MODEL_CONFIG['mlp']['learning_rate'],
        weight_decay=MODEL_CONFIG['mlp']['weight_decay'],
        patience=MODEL_CONFIG['mlp']['patience'],
        factor=MODEL_CONFIG['mlp']['factor']
    )
    mlp_trainer.save_model('mlp_model.pth')
    
    print("\n" + "="*50)
    print("Training TabNet model...")
    print("="*50)
    cat_dims = list(data_processor.get_embedding_dimensions().values())
    cat_idxs = [data_processor.feature_cols.index(col) for col in data_processor.categorical_cols]
    
    tabnet_model = build_tabnet_model(input_dim, cat_dims=cat_dims, cat_idxs=cat_idxs)
    
    X_train_tab = X_tab_train.numpy()
    y_train_tab = y_tab_train.numpy().reshape(-1, 1)
    X_test_tab = X_tab_test.numpy()
    y_test_tab = y_tab_test.numpy().reshape(-1, 1)
    
    tabnet_model.fit(
        X_train=X_train_tab, y_train=y_train_tab,
        eval_set=[(X_test_tab, y_test_tab)],
        eval_name=['val'],
        eval_metric=['mae', 'rmse'],
        max_epochs=MODEL_CONFIG['tabnet']['epochs'],
        patience=MODEL_CONFIG['tabnet']['patience'],
        batch_size=MODEL_CONFIG['tabnet']['batch_size'],
        virtual_batch_size=MODEL_CONFIG['tabnet']['batch_size'] // 2,
        num_workers=0,
        drop_last=False
    )
    
    tabnet_model.save_model(os.path.join(MODEL_DIR, 'tabnet_model'))
    
    bilstm_preds = bilstm_trainer.predict(X_seq_test)
    tcn_preds = tcn_trainer.predict(X_seq_test)
    mlp_preds = mlp_trainer.predict(X_tab_test)
    tabnet_preds = tabnet_model.predict(X_test_tab).reshape(-1, 1)
    
    bilstm_metrics = calculate_metrics(y_seq_test.numpy(), bilstm_preds)
    tcn_metrics = calculate_metrics(y_seq_test.numpy(), tcn_preds)
    mlp_metrics = calculate_metrics(y_tab_test.numpy(), mlp_preds)
    tabnet_metrics = calculate_metrics(y_test_tab, tabnet_preds)
    
    print("\n" + "="*50)
    print("Model Evaluation Results")
    print("="*50)
    print(f"BiLSTM metrics: {bilstm_metrics}")
    print(f"TCN metrics: {tcn_metrics}")
    print(f"Deep MLP metrics: {mlp_metrics}")
    print(f"TabNet metrics: {tabnet_metrics}")
    
    bilstm_trainer.plot_loss_curve(os.path.join('static', 'bilstm_loss_curve.png'))
    tcn_trainer.plot_loss_curve(os.path.join('static', 'tcn_loss_curve.png'))
    mlp_trainer.plot_loss_curve(os.path.join('static', 'mlp_loss_curve.png'))
    
    preds_dict = {
        'bilstm': bilstm_preds,
        'tcn': tcn_preds,
        'mlp': mlp_preds,
        'tabnet': tabnet_preds
    }
    
    metrics_dict = {
        'bilstm': bilstm_metrics,
        'tcn': tcn_metrics,
        'mlp': mlp_metrics,
        'tabnet': tabnet_metrics
    }
    
    plot_scatter_comparison(y_seq_test.numpy(), y_tab_test.numpy(), preds_dict, 
                           os.path.join('static', 'scatter_comparison.png'))
    plot_radar_comparison(metrics_dict, 
                         os.path.join('static', 'radar_comparison.png'))
    plot_residual_histogram(y_seq_test.numpy(), y_tab_test.numpy(), preds_dict, 
                           os.path.join('static', 'residual_histogram.png'))
    plot_metric_bar_chart(metrics_dict, 
                         os.path.join('static', 'metric_bar_chart.png'))
    
    feature_importance = None
    if hasattr(tabnet_model, 'feature_importances_'):
        fi_list = []
        for i, name in enumerate(data_processor.feature_cols):
            if i < len(tabnet_model.feature_importances_):
                fi_list.append({'feature': name, 'importance': tabnet_model.feature_importances_[i]})
        fi_list.sort(key=lambda x: x['importance'], reverse=True)
        feature_importance = fi_list[:10]
        plot_feature_importance(feature_importance, os.path.join('static', 'feature_importance.png'))
    
    with open(os.path.join(MODEL_DIR, 'metrics.pkl'), 'wb') as f:
        pickle.dump({
            'bilstm': bilstm_metrics,
            'tcn': tcn_metrics,
            'mlp': mlp_metrics,
            'tabnet': tabnet_metrics,
            'bilstm_losses': bilstm_train_losses,
            'tcn_losses': tcn_val_losses,
            'mlp_losses': mlp_val_losses,
            'feature_importance': feature_importance
        }, f)
    
    return bilstm_trainer, tcn_trainer, mlp_trainer, tabnet_model, metrics_dict

if __name__ == '__main__':
    from data_processor import DataProcessor
    
    processor = DataProcessor()
    processor.load_data()
    processor.preprocess()
    processor.create_features()
    processor.normalize_data()
    
    train_models(processor)
