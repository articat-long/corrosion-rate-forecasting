## 改进BNN模型以优化覆盖率至0.95左右
## 主要改进：调整损失函数、增加温度系数校准、优化不确定性估计

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FormatStrFormatter
from scipy import stats

# 设置字体显示
plt.rcParams['font.sans-serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['legend.fontsize'] = 10

# 1. 数据加载与预处理
def load_and_preprocess_data(file_path):
    data = pd.read_excel(file_path)
    X = data.iloc[:, :-1].values
    y = data.iloc[:, -1].values
    
    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    return X_train, X_test, y_train, y_test, scaler_X, data.columns[:-1]

# 2. 其他模型保持不变
def train_gpr_model(X_train, y_train):
    kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
    gpr = GaussianProcessRegressor(
        kernel=kernel, 
        alpha=0.1,
        n_restarts_optimizer=10,
        random_state=42
    )
    gpr.fit(X_train, y_train)
    return gpr

def train_rf_model(X_train, y_train):
    rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    return rf

def train_etr_model(X_train, y_train):
    etr = ExtraTreesRegressor(
        n_estimators=50,
        max_depth=5,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    etr.fit(X_train, y_train)
    return etr

# 3. 改进的贝叶斯神经网络模型 (BNN)
class ImprovedBayesianNet(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ImprovedBayesianNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)  # 新增批归一化
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.bn2 = nn.BatchNorm1d(hidden_size)  # 新增批归一化
        self.mu_head = nn.Linear(hidden_size, 1)
        self.sigma_head = nn.Linear(hidden_size, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)  # 新增 dropout 防止过拟合
        
        # 新增温度系数，用于校准不确定性
        self.temperature = nn.Parameter(torch.tensor(1.0))  # 初始值设为1.0

    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        mu = self.mu_head(x)
        # 使用温度系数调整sigma，temperature越小，sigma越大
        sigma = torch.exp(self.sigma_head(x) / self.temperature)  # 温度系数校准
        return mu, sigma

def train_improved_bnn_model(X_train, y_train, input_size, sensitive_feature_idx, 
                            epochs=300, batch_size=16, hidden_size=64):
    """训练改进版本的BNN模型，优化覆盖率至0.95左右"""
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
    
    # 划分训练集和验证集，用于监控覆盖率
    X_train_sub, X_val, y_train_sub, y_val = train_test_split(
        X_train_tensor, y_train_tensor, test_size=0.15, random_state=42
    )
    
    train_dataset = TensorDataset(X_train_sub, y_train_sub)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    model = ImprovedBayesianNet(input_size, hidden_size)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)  # 增加权重衰减
    
    lambda_uncertainty = 0.05  # 降低不确定性损失权重，避免sigma被过度压缩
    lambda_sensitive = 0.05    # 降低敏感特征权重
    lambda_coverage = 0.2      # 新增覆盖率损失权重
    
    best_coverage = 0.0
    patience = 20
    counter = 0

    # 改进的损失函数 - 增加覆盖率导向的损失项
    def coverage_aware_loss(y_true, mu, sigma):
        # 基础MSE损失
        mse_loss = torch.mean((y_true - mu) **2)
        
        # 不确定性损失 - 使用更柔和的惩罚
        uncertainty_loss = torch.mean(torch.log(sigma** 2) + 1/(sigma **2))
        
        # 覆盖率导向损失 - 鼓励真实值落在区间内
        # 计算落在区间外的样本比例
        lower = mu - 1.96 * sigma
        upper = mu + 1.96 * sigma
        outside = (y_true < lower) | (y_true > upper)
        coverage_loss = torch.mean(outside.float())  # 希望这个值接近0.05
        
        # 敏感特征项 - 保持对敏感参数的敏感性但权重降低
        sensitive_features = x[:, sensitive_feature_idx]
        sensitive_impact = torch.mean(torch.abs(sensitive_features.unsqueeze(1) * sigma))
        
        return (mse_loss + 
                lambda_uncertainty * uncertainty_loss + 
                lambda_coverage * coverage_loss +  # 新增覆盖率损失
                lambda_sensitive * sensitive_impact)
    
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for batch_X, batch_y in train_loader:
            x = batch_X  # 用于访问敏感特征
            optimizer.zero_grad()
            mu, sigma = model(batch_X)
            loss = coverage_aware_loss(batch_y, mu, sigma)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        # 每10轮验证覆盖率并调整
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_mu, val_sigma = model(X_val)
                val_lower = val_mu - 1.96 * val_sigma
                val_upper = val_mu + 1.96 * val_sigma
                coverage = torch.mean(((y_val >= val_lower) & (y_val <= val_upper)).float()).item()
            
            current_loss = running_loss/len(train_loader)
            print(f'Improved BNN Epoch [{epoch+1}/{epochs}], Loss: {current_loss:.6f}, '
                  f'Validation Coverage: {coverage:.4f}, Temperature: {model.temperature.item():.4f}')
            
            # 早停策略 - 保存覆盖率最佳的模型
            if abs(coverage - 0.95) < abs(best_coverage - 0.95):
                best_coverage = coverage
                best_model_state = model.state_dict()
                counter = 0
            else:
                counter += 1
                if counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}, best coverage: {best_coverage:.4f}")
                    break
            
            model.train()
    
    # 加载最佳模型权重
    model.load_state_dict(best_model_state)
    return model

def train_original_bnn_model(X_train, y_train, input_size, epochs=200, batch_size=8, hidden_size=32):
    """原始BNN模型保持不变，用于对比"""
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
    
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    model = ImprovedBayesianNet(input_size, hidden_size)  # 使用相同网络结构便于对比
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    lambda_value = 0.1
    
    def custom_loss(y_true, mu, sigma):
        mse_loss = torch.mean((y_true - mu) **2)
        uncertainty_loss = torch.mean(sigma** 2)
        return mse_loss + lambda_value * uncertainty_loss
    
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            mu, sigma = model(batch_X)
            loss = custom_loss(batch_y, mu, sigma)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            print(f'Original BNN Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.6f}')
    
    return model

# 4. 模型评估
def evaluate_model(y_true, y_pred, y_std=None):
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    
    metrics = {
        'MSE': mse,
        'MAE': mae,
        'RMSE': np.sqrt(mse),
        'Errors': np.abs(y_true - y_pred)
    }
    
    if y_std is not None:
        lower = y_pred - 1.96 * y_std
        upper = y_pred + 1.96 * y_std
        coverage = np.mean((y_true >= lower) & (y_true <= upper))
        metrics['Coverage'] = coverage
        metrics['Calibration Error'] = abs(0.95 - coverage)
        metrics['Avg Interval Width'] = np.mean(upper - lower)
        metrics['Interval Widths'] = upper - lower
    
    return metrics

# 5. 预测函数
def rf_predict_with_uncertainty(model, X):
    tree_preds = np.array([tree.predict(X) for tree in model.estimators_])
    y_pred = np.mean(tree_preds, axis=0)
    y_std = np.std(tree_preds, axis=0)
    return y_pred, y_std

def etr_predict_with_uncertainty(model, X):
    tree_preds = np.array([tree.predict(X) for tree in model.estimators_])
    y_pred = np.mean(tree_preds, axis=0)
    y_std = np.std(tree_preds, axis=0)
    return y_pred, y_std

def bnn_predict_with_uncertainty(model, X):
    model.eval()
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X)
        mu, sigma = model(X_tensor)
        return mu.numpy().flatten(), sigma.numpy().flatten()

# 6. 可视化函数保持不变
def visualize_results(y_test, models_preds, feature_names):
    fig, axes = plt.subplots(2, 3, figsize=(4*len(models_preds), 10))
    axes = axes.flatten()
        
    for i, (name, (y_pred, y_std, model)) in enumerate(models_preds.items()):
        axes[i].scatter(y_test, y_pred, alpha=0.6, s=50, edgecolors='k', linewidths=0.5)
        axes[i].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
        axes[i].set_xlabel('True Corrosion Rate (mm/a)')
        axes[i].set_ylabel(f'{name} Predicted Rate (mm/a)')
        axes[i].set_title(f'{name} Prediction Performance')
        axes[i].grid(True, alpha=0.3, linestyle='--')
        axes[i].xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        axes[i].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    
    plt.tight_layout()
    plt.show()
    
    plt.figure(figsize=(14, 7))
    sample_count = min(50, len(y_test))
    x = range(sample_count)
    
    for name, (y_pred, y_std, _) in models_preds.items():
        plt.plot(x, y_pred[:sample_count], label=f'{name} Prediction', linewidth=2, alpha=0.8)
        if y_std is not None:
            plt.fill_between(
                x, 
                y_pred[:sample_count] - 1.96 * y_std[:sample_count],
                y_pred[:sample_count] + 1.96 * y_std[:sample_count],
                alpha=0.2
            )
    
    plt.plot(x, y_test[:sample_count], 'k--', label='True Value', linewidth=2, alpha=0.7)
    plt.xlabel('Sample Index')
    plt.ylabel('Corrosion Rate (mm/a)')
    plt.title('Corrosion Rate Predictions with 95% Confidence Intervals')
    plt.legend(loc='upper right', frameon=True, framealpha=0.9)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.show()
    
    for model_name in ['Random Forest', 'Extra Trees Regressor']:
        if model_name in models_preds:
            model = models_preds[model_name][2]
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                indices = np.argsort(importances)[::-1]
                feature_labels = [feature_names[i] for i in indices]
                
                plt.figure(figsize=(10, 6))
                bars = plt.bar(range(len(importances)), importances[indices], 
                               color='skyblue', edgecolor='black')
                
                for bar in bars:
                    height = bar.get_height()
                    plt.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                            f'{height:.3f}', ha='center', va='bottom')
                
                plt.xticks(range(len(importances)), feature_labels, rotation=45, ha='right')
                plt.xlabel('Features')
                plt.ylabel('Importance Score')
                plt.title(f'{model_name} Feature Importance Analysis')
                plt.ylim(0, max(importances) * 1.1)
                plt.grid(True, alpha=0.3, linestyle='--', axis='y')
                plt.tight_layout()
                plt.show()

def compare_bnn_versions(X_test, y_test, original_pred, improved_pred, sensitive_feature_name):
    plt.figure(figsize=(12, 6))
    
    original_width = 2 * 1.96 * original_pred[1]
    improved_width = 2 * 1.96 * improved_pred[1]
    
    plt.subplot(1, 2, 1)
    plt.boxplot([original_width, improved_width], labels=['Original BNN', 'Improved BNN'])
    plt.ylabel('95% Confidence Interval Width')
    plt.title(f'Interval Width Comparison (Sensitive to {sensitive_feature_name})')
    plt.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    plt.subplot(1, 2, 2)
    sample_count = min(50, len(y_test))
    plt.scatter(range(sample_count), np.abs(y_test[:sample_count] - original_pred[0][:sample_count]), 
                alpha=0.6, label='Original BNN Error', color='blue')
    plt.scatter(range(sample_count), np.abs(y_test[:sample_count] - improved_pred[0][:sample_count]), 
                alpha=0.6, label='Improved BNN Error', color='red')
    
    plt.xlabel('Sample Index')
    plt.ylabel('Absolute Error')
    plt.title(f'Prediction Error Comparison (Sensitive to {sensitive_feature_name})')
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.show()
    
    plt.figure(figsize=(10, 6))
    sample_count = min(50, len(y_test))
    plt.scatter(X_test[:, sensitive_feature_idx][:sample_count], 
                original_pred[1][:sample_count], alpha=0.6, label='Original BNN Uncertainty', color='blue')
    plt.scatter(X_test[:, sensitive_feature_idx][:sample_count], 
                improved_pred[1][:sample_count], alpha=0.6, label='Improved BNN Uncertainty', color='red')
    
    plt.xlabel(f'{sensitive_feature_name} (Standardized)')
    plt.ylabel('Prediction Std Dev')
    plt.title(f'Relationship Between {sensitive_feature_name} and Prediction Uncertainty')
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.show()

def compare_models(models_metrics):
    metrics_data = {k: {m: v for m, v in metrics.items() if m not in ['Errors', 'Interval Widths']} 
                   for k, metrics in models_metrics.items()}
    metrics_df = pd.DataFrame(metrics_data).T
    
    print("\nModel Performance Metrics:")
    print(metrics_df.round(4))
    
    metrics = metrics_df.columns.tolist()
    n_metrics = len(metrics)
    
    fig, axes = plt.subplots(2, (n_metrics + 1) // 2, figsize=(5 * ((n_metrics + 1) // 2), 10))
    axes = axes.flatten()
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        sns.barplot(x=metrics_df.index, y=metric, data=metrics_df, ax=ax, 
                   palette='viridis', edgecolor='black')
        
        for p in ax.patches:
            height = p.get_height()
            ax.text(p.get_x() + p.get_width()/2., height + 0.01 * height,
                    f'{height:.4f}', ha='center', va='bottom', rotation=0)
        
        ax.set_title(f'{metric} Comparison')
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')
        ax.tick_params(axis='x', rotation=45)
        
        if metric == 'Coverage':
            ax.axhline(y=0.95, color='r', linestyle='--', label='Target Coverage')
            ax.legend()
    
    for i in range(n_metrics, len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.show()
    
    return metrics_df

def perform_statistical_tests(models_metrics):
    model_names = list(models_metrics.keys())
    results = {}
    
    print("\n=== Statistical T-Tests Between Models ===")
    
    print("\n--- Prediction Accuracy Comparison (Absolute Errors) ---")
    results['accuracy'] = {}
    
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            model1 = model_names[i]
            model2 = model_names[j]
            
            errors1 = models_metrics[model1]['Errors']
            errors2 = models_metrics[model2]['Errors']
            
            t_stat, p_value = stats.ttest_rel(errors1, errors2)
            significance = "Significant" if p_value < 0.05 else "Not Significant"
            
            results['accuracy'][(model1, model2)] = {
                't_statistic': t_stat,
                'p_value': p_value,
                'significance': significance
            }
            
            print(f"{model1} vs {model2}:")
            print(f"  T-statistic: {t_stat:.4f}")
            print(f"  P-value: {p_value:.6f}")
            print(f"  Conclusion: {significance} difference (α=0.05)")
            print(f"  Mean Error - {model1}: {np.mean(errors1):.4f}, {model2}: {np.mean(errors2):.4f}\n")
    
    print("\n--- Uncertainty Quantification Comparison (Interval Widths) ---")
    results['uncertainty'] = {}
    
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            model1 = model_names[i]
            model2 = model_names[j]
            
            widths1 = models_metrics[model1]['Interval Widths']
            widths2 = models_metrics[model2]['Interval Widths']
            
            t_stat, p_value = stats.ttest_rel(widths1, widths2)
            significance = "Significant" if p_value < 0.05 else "Not Significant"
            
            results['uncertainty'][(model1, model2)] = {
                't_statistic': t_stat,
                'p_value': p_value,
                'significance': significance
            }
            
            print(f"{model1} vs {model2}:")
            print(f"  T-statistic: {t_stat:.4f}")
            print(f"  P-value: {p_value:.6f}")
            print(f"  Conclusion: {significance} difference (α=0.05)")
            print(f"  Mean Interval Width - {model1}: {np.mean(widths1):.4f}, {model2}: {np.mean(widths2):.4f}\n")
    
    visualize_statistical_results(results, model_names)
    
    return results

def visualize_statistical_results(test_results, model_names):
    n_models = len(model_names)
    
    p_matrix_accuracy = np.zeros((n_models, n_models))
    p_matrix_uncertainty = np.zeros((n_models, n_models))
    
    for (i, j), res in test_results['accuracy'].items():
        idx1 = model_names.index(i)
        idx2 = model_names.index(j)
        p_matrix_accuracy[idx1, idx2] = res['p_value']
        p_matrix_accuracy[idx2, idx1] = res['p_value']
    
    for (i, j), res in test_results['uncertainty'].items():
        idx1 = model_names.index(i)
        idx2 = model_names.index(j)
        p_matrix_uncertainty[idx1, idx2] = res['p_value']
        p_matrix_uncertainty[idx2, idx1] = res['p_value']
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    sns.heatmap(p_matrix_accuracy, annot=True, fmt=".4f", cmap="coolwarm", 
                xticklabels=model_names, yticklabels=model_names, ax=axes[0],
                vmin=0, vmax=0.05, cbar_kws={'label': 'p-value'})
    axes[0].set_title('P-values for Accuracy (Absolute Error) Comparisons')
    
    sns.heatmap(p_matrix_uncertainty, annot=True, fmt=".4f", cmap="coolwarm", 
                xticklabels=model_names, yticklabels=model_names, ax=axes[1],
                vmin=0, vmax=0.05, cbar_kws={'label': 'p-value'})
    axes[1].set_title('P-values for Uncertainty (Interval Width) Comparisons')
    
    plt.tight_layout()
    plt.show()

# 主函数
def main(file_path, sensitive_feature_name):
    X_train, X_test, y_train, y_test, scaler, feature_names = load_and_preprocess_data(file_path)
    input_size = X_train.shape[1]
    
    global sensitive_feature_idx
    sensitive_feature_idx = np.where(feature_names == sensitive_feature_name)[0][0]
    print(f"Setting '{sensitive_feature_name}' as sensitive feature, index: {sensitive_feature_idx}")
    
    print("\nTraining Gaussian Process Regression model...")
    gpr_model = train_gpr_model(X_train, y_train)
    
    print("\nTraining Random Forest model...")
    rf_model = train_rf_model(X_train, y_train)
    
    print("\nTraining Extra Trees Regressor model...")
    etr_model = train_etr_model(X_train, y_train)
    
    print("\nTraining Original Bayesian Neural Network model...")
    original_bnn_model = train_original_bnn_model(X_train, y_train, input_size)
    
    print("\nTraining Improved Bayesian Neural Network model...")
    improved_bnn_model = train_improved_bnn_model(
        X_train, y_train, input_size, sensitive_feature_idx
    )
    
    print("\nMaking model predictions...")
    gpr_pred, gpr_std = gpr_model.predict(X_test, return_std=True)
    rf_pred, rf_std = rf_predict_with_uncertainty(rf_model, X_test)
    etr_pred, etr_std = etr_predict_with_uncertainty(etr_model, X_test)
    original_bnn_pred, original_bnn_std = bnn_predict_with_uncertainty(original_bnn_model, X_test)
    improved_bnn_pred, improved_bnn_std = bnn_predict_with_uncertainty(improved_bnn_model, X_test)
    
    all_models_preds = {
        'Gaussian Process Regression': (gpr_pred, gpr_std, gpr_model),
        'Random Forest': (rf_pred, rf_std, rf_model),
        'Extra Trees Regressor': (etr_pred, etr_std, etr_model),
        'Original Bayesian NN': (original_bnn_pred, original_bnn_std, original_bnn_model),
        'Improved Bayesian NN': (improved_bnn_pred, improved_bnn_std, improved_bnn_model)
    }
    
    all_models_metrics = {}
    for name, (y_pred, y_std, _) in all_models_preds.items():
        print(f"\n{name} Evaluation Metrics:")
        metrics = evaluate_model(y_test, y_pred, y_std)
        all_models_metrics[name] = metrics
        print_metrics = {k: v for k, v in metrics.items() if k not in ['Errors', 'Interval Widths']}
        for key, value in print_metrics.items():
            print(f"{key}: {value:.4f}")
    
    visualize_results(y_test, all_models_preds, feature_names)
    metrics_df = compare_models(all_models_metrics)
    
    compare_bnn_versions(
        X_test, y_test, 
        (original_bnn_pred, original_bnn_std), 
        (improved_bnn_pred, improved_bnn_std),
        sensitive_feature_name
    )
    
    test_results = perform_statistical_tests(all_models_metrics)
    
    return all_models_preds, all_models_metrics, metrics_df, test_results

if __name__ == "__main__":
    data_file_path = "data-num-english-9D.xlsx"  # 替换为实际数据路径
    sensitive_feature = "CIC"  # 假设的缓蚀剂浓度列名
    models_preds, models_metrics, metrics_df, test_results = main(data_file_path, sensitive_feature)
