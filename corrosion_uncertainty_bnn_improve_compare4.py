## 改进BNN，通过改进损失函数（如加入参数敏感项），使模型对高影响参数（如缓蚀剂浓度）的波动更敏感，输出更精准的区间
## 增加ETR模型对比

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
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor  # 新增ETR模型
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FormatStrFormatter

# 设置字体显示（确保英文正常显示）
# plt.rcParams["font.family"] = ["Arial", "Helvetica", "sans-serif"]
plt.rcParams['font.sans-serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.size'] = 10  # 全局字体大小
plt.rcParams['axes.labelsize'] = 12  # 坐标轴标签大小
plt.rcParams['axes.titlesize'] = 14  # 标题大小
plt.rcParams['legend.fontsize'] = 10  # 图例大小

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

# 2. 高斯过程回归模型 (GPR)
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

# 3. 随机森林模型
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

# 3.1 新增：Extra Trees Regressor模型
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

# 4. 贝叶斯神经网络模型 (BNN) - 包含原始和改进版本
class BayesianNet(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(BayesianNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.mu_head = nn.Linear(hidden_size, 1)
        self.sigma_head = nn.Linear(hidden_size, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        mu = self.mu_head(x)
        sigma = torch.exp(self.sigma_head(x))  # 确保sigma为正
        return mu, sigma

def train_original_bnn_model(X_train, y_train, input_size, epochs=200, batch_size=8, hidden_size=32):
    """训练原始版本的BNN模型"""
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
    
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    model = BayesianNet(input_size, hidden_size)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    lambda_value = 0.1
    
    # 原始损失函数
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

def train_improved_bnn_model(X_train, y_train, input_size, sensitive_feature_idx, 
                            epochs=200, batch_size=8, hidden_size=32):
    """训练改进版本的BNN模型，加入参数敏感项"""
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
    
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    model = BayesianNet(input_size, hidden_size)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    lambda_uncertainty = 0.1
    lambda_sensitive = 0.1  # 敏感特征项的权重
    
    # 改进的损失函数 - 加入参数敏感项
    def sensitive_loss(y_true, mu, sigma, x, sensitive_feature_idx):
        # 基础MSE损失
        mse_loss = torch.mean((y_true - mu) **2)
        # 不确定性损失
        uncertainty_loss = torch.mean(sigma** 2)
        # 敏感特征项 - 对高影响参数的变化更敏感
        # 提取敏感特征
        sensitive_features = x[:, sensitive_feature_idx]
        # 计算敏感特征的梯度对输出的影响
        sensitive_impact = torch.mean(torch.abs(sensitive_features.unsqueeze(1) * sigma))
        
        return mse_loss + lambda_uncertainty * uncertainty_loss + lambda_sensitive * sensitive_impact
    
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            mu, sigma = model(batch_X)
            loss = sensitive_loss(batch_y, mu, sigma, batch_X, sensitive_feature_idx)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            print(f'Improved BNN Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.6f}')
    
    return model

# 5. 模型评估
def evaluate_model(y_true, y_pred, y_std=None):
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    
    metrics = {
        'MSE': mse,
        'MAE': mae,
        'RMSE': np.sqrt(mse)
    }
    
    if y_std is not None:
        lower = y_pred - 1.96 * y_std
        upper = y_pred + 1.96 * y_std
        coverage = np.mean((y_true >= lower) & (y_true <= upper))
        metrics['Coverage'] = coverage  # 覆盖率改为英文
        metrics['Calibration Error'] = abs(0.95 - coverage)  # 校准误差改为英文
        metrics['Avg Interval Width'] = np.mean(upper - lower)  # 平均区间宽度改为英文
    
    return metrics

# 6. 预测函数
def rf_predict_with_uncertainty(model, X):
    tree_preds = np.array([tree.predict(X) for tree in model.estimators_])
    y_pred = np.mean(tree_preds, axis=0)
    y_std = np.std(tree_preds, axis=0)
    return y_pred, y_std

# 新增：ETR模型预测函数（与RF类似）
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

# 7. 增强版可视化函数
def visualize_results(y_test, models_preds, feature_names):
    """增强特征重要性图和模型对比柱状图"""
    # 1. 预测值 vs 真实值散点图
    # fig, axes = plt.subplots(1, len(models_preds), figsize=(6*len(models_preds), 5))
    fig, axes = plt.subplots(2, 3, figsize=(4*len(models_preds), 10))
    axes = axes.flatten()  # 转为一维数组便于遍历
    if len(models_preds) == 1:
        axes = [axes]
        
    for i, (name, (y_pred, y_std, model)) in enumerate(models_preds.items()):
        axes[i].scatter(y_test, y_pred, alpha=0.6, s=50, edgecolors='k', linewidths=0.5)
        axes[i].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
        axes[i].set_xlabel('True Corrosion Rate (mm/a)')  # 改为英文
        axes[i].set_ylabel(f'{name} Predicted Rate (mm/a)')  # 改为英文
        axes[i].set_title(f'{name} Prediction Performance')  # 改为英文
        axes[i].grid(True, alpha=0.3, linestyle='--')
        axes[i].xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        axes[i].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    
    plt.tight_layout()
    plt.show()
    
    # 2. 预测及不确定性区间对比
    plt.figure(figsize=(14, 7))
    sample_count = min(50, len(y_test))
    x = range(sample_count)
    
    for name, (y_pred, y_std, _) in models_preds.items():
        plt.plot(x, y_pred[:sample_count], label=f'{name} Prediction', linewidth=2, alpha=0.8)  # 改为英文
        if y_std is not None:
            plt.fill_between(
                x, 
                y_pred[:sample_count] - 1.96 * y_std[:sample_count],
                y_pred[:sample_count] + 1.96 * y_std[:sample_count],
                alpha=0.2
            )
    
    plt.plot(x, y_test[:sample_count], 'k--', label='True Value', linewidth=2, alpha=0.7)  # 改为英文
    plt.xlabel('Sample Index')  # 改为英文
    plt.ylabel('Corrosion Rate (mm/a)')  # 改为英文
    plt.title('Corrosion Rate Predictions with 95% Confidence Intervals')  # 改为英文
    plt.legend(loc='upper right', frameon=True, framealpha=0.9)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.show()
    
    # 3. 随机森林和ETR特征重要性图（增强版）
    for model_name in ['Random Forest', 'Extra Trees Regressor']:  # 新增ETR特征重要性
        if model_name in models_preds:
            model = models_preds[model_name][2]
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                indices = np.argsort(importances)[::-1]
                feature_labels = [feature_names[i] for i in indices]
                
                plt.figure(figsize=(10, 6))
                bars = plt.bar(range(len(importances)), importances[indices], 
                               color='skyblue', edgecolor='black')
                
                # 添加数值标签
                for bar in bars:
                    height = bar.get_height()
                    plt.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                            f'{height:.3f}', ha='center', va='bottom')
                
                plt.xticks(range(len(importances)), feature_labels, rotation=45, ha='right')
                plt.xlabel('Features')  # 改为英文
                plt.ylabel('Importance Score')  # 改为英文
                plt.title(f'{model_name} Feature Importance Analysis')  # 改为英文
                plt.ylim(0, max(importances) * 1.1)  # 留出标签空间
                plt.grid(True, alpha=0.3, linestyle='--', axis='y')
                plt.tight_layout()
                plt.show()

# 8. BNN改进前后对比可视化
def compare_bnn_versions(X_test, y_test, original_pred, improved_pred, sensitive_feature_name):
    """对比原始和改进版BNN的性能"""
    # 1. 不确定性区间宽度对比
    plt.figure(figsize=(12, 6))
    
    # 计算区间宽度
    original_width = 2 * 1.96 * original_pred[1]  # 2*1.96*std
    improved_width = 2 * 1.96 * improved_pred[1]
    
    # 绘制箱线图比较区间宽度分布
    plt.subplot(1, 2, 1)
    plt.boxplot([original_width, improved_width], labels=['Original BNN', 'Improved BNN'])  # 改为英文
    plt.ylabel('95% Confidence Interval Width')  # 改为英文
    plt.title(f'Interval Width Comparison (Sensitive to {sensitive_feature_name})')  # 改为英文
    plt.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    # 2. 预测误差与敏感特征关系
    plt.subplot(1, 2, 2)
    # 获取敏感特征值（这里假设使用测试集的前50个样本）
    sample_count = min(50, len(y_test))
    
    # 绘制预测误差
    plt.scatter(range(sample_count), np.abs(y_test[:sample_count] - original_pred[0][:sample_count]), 
                alpha=0.6, label='Original BNN Error', color='blue')  # 改为英文
    plt.scatter(range(sample_count), np.abs(y_test[:sample_count] - improved_pred[0][:sample_count]), 
                alpha=0.6, label='Improved BNN Error', color='red')  # 改为英文
    
    plt.xlabel('Sample Index')  # 改为英文
    plt.ylabel('Absolute Error')  # 改为英文
    plt.title(f'Prediction Error Comparison (Sensitive to {sensitive_feature_name})')  # 改为英文
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.show()
    
    # 3. 敏感特征变化对预测的影响
    plt.figure(figsize=(10, 6))
    # 这里简单展示敏感特征与预测不确定性的关系
    plt.scatter(X_test[:, sensitive_feature_idx][:sample_count], 
                original_pred[1][:sample_count], alpha=0.6, label='Original BNN Uncertainty', color='blue')  # 改为英文
    plt.scatter(X_test[:, sensitive_feature_idx][:sample_count], 
                improved_pred[1][:sample_count], alpha=0.6, label='Improved BNN Uncertainty', color='red')  # 改为英文
    
    plt.xlabel(f'{sensitive_feature_name} (Standardized)')  # 改为英文
    plt.ylabel('Prediction Std Dev')  # 改为英文
    plt.title(f'Relationship Between {sensitive_feature_name} and Prediction Uncertainty')  # 改为英文
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.show()

# 9. 增强版模型对比柱状图
def compare_models(models_metrics):
    """生成包含所有指标的对比柱状图，按指标分组展示"""
    metrics_df = pd.DataFrame(models_metrics).T
    
    # 打印详细指标
    print("\nModel Performance Metrics:")  # 改为英文
    print(metrics_df.round(4))
    
    # 按指标分组绘制柱状图
    metrics = metrics_df.columns.tolist()
    n_metrics = len(metrics)
    
    # 设置画布大小，根据指标数量动态调整
    fig, axes = plt.subplots(2, (n_metrics + 1) // 2, figsize=(5 * ((n_metrics + 1) // 2), 10))
    axes = axes.flatten()  # 转为一维数组便于遍历
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        sns.barplot(x=metrics_df.index, y=metric, data=metrics_df, ax=ax, 
                   palette='viridis', edgecolor='black')
        
        # 添加数值标签
        for p in ax.patches:
            height = p.get_height()
            ax.text(p.get_x() + p.get_width()/2., height + 0.01 * height,
                    f'{height:.4f}', ha='center', va='bottom', rotation=0)
        
        ax.set_title(f'{metric} Comparison')  # 改为英文
        # ax.set_xlabel('Models')  # 改为英文
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')
        ax.tick_params(axis='x', rotation=45)
        
        # 针对覆盖率设置y轴范围为0-1，便于直观比较
        if metric == 'Coverage':
            ax.set_ylim(0, 1.0)
    
    # 隐藏未使用的子图
    for i in range(n_metrics, len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.show()
    
    return metrics_df

# 主函数
def main(file_path, sensitive_feature_name):
    X_train, X_test, y_train, y_test, scaler, feature_names = load_and_preprocess_data(file_path)
    input_size = X_train.shape[1]
    
    # 获取敏感特征的索引（如缓蚀剂浓度）
    global sensitive_feature_idx
    sensitive_feature_idx = np.where(feature_names == sensitive_feature_name)[0][0]
    print(f"Setting '{sensitive_feature_name}' as sensitive feature, index: {sensitive_feature_idx}")  # 改为英文
    
    print("\nTraining Gaussian Process Regression model...")  # 改为英文
    gpr_model = train_gpr_model(X_train, y_train)
    
    print("\nTraining Random Forest model...")  # 改为英文
    rf_model = train_rf_model(X_train, y_train)
    
    print("\nTraining Extra Trees Regressor model...")  # 新增ETR训练提示
    etr_model = train_etr_model(X_train, y_train)
    
    print("\nTraining Original Bayesian Neural Network model...")  # 改为英文
    original_bnn_model = train_original_bnn_model(X_train, y_train, input_size)
    
    print("\nTraining Improved Bayesian Neural Network model...")  # 改为英文
    improved_bnn_model = train_improved_bnn_model(
        X_train, y_train, input_size, sensitive_feature_idx
    )
    
    print("\nMaking model predictions...")  # 改为英文
    gpr_pred, gpr_std = gpr_model.predict(X_test, return_std=True)
    rf_pred, rf_std = rf_predict_with_uncertainty(rf_model, X_test)
    etr_pred, etr_std = etr_predict_with_uncertainty(etr_model, X_test)  # 新增ETR预测
    original_bnn_pred, original_bnn_std = bnn_predict_with_uncertainty(original_bnn_model, X_test)
    improved_bnn_pred, improved_bnn_std = bnn_predict_with_uncertainty(improved_bnn_model, X_test)
    
    # 所有模型的预测结果（包含新增的ETR）
    all_models_preds = {
        'Gaussian Process Regression': (gpr_pred, gpr_std, gpr_model),
        'Random Forest': (rf_pred, rf_std, rf_model),
        'Extra Trees Regressor': (etr_pred, etr_std, etr_model),  # 新增ETR
        'Original Bayesian NN': (original_bnn_pred, original_bnn_std, original_bnn_model),
        'Improved Bayesian NN': (improved_bnn_pred, improved_bnn_std, improved_bnn_model)
    }
    
    # 评估所有模型
    all_models_metrics = {}
    for name, (y_pred, y_std, _) in all_models_preds.items():
        print(f"\n{name} Evaluation Metrics:")  # 改为英文
        metrics = evaluate_model(y_test, y_pred, y_std)
        all_models_metrics[name] = metrics
        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")
    
    # 可视化所有模型结果
    visualize_results(y_test, all_models_preds, feature_names)
    metrics_df = compare_models(all_models_metrics)
    
    # 专门对比BNN改进前后的结果
    compare_bnn_versions(
        X_test, y_test, 
        (original_bnn_pred, original_bnn_std), 
        (improved_bnn_pred, improved_bnn_std),
        sensitive_feature_name
    )
    
    return all_models_preds, all_models_metrics, metrics_df

if __name__ == "__main__":
    data_file_path = "data-num-english-9D.xlsx"  # 替换为实际数据路径
    # 指定敏感特征名称（如缓蚀剂浓度，根据实际数据中的列名调整）
    sensitive_feature = "CIC"  # 假设的缓蚀剂浓度列名
    models_preds, models_metrics, metrics_df = main(data_file_path, sensitive_feature)