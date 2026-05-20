## 基于控制变量法分析特征敏感性的实现方案，通过固定其他特征仅让目标特征波动 ±10%，对比 ETR 和改进 BNN 模型的预测结果及置信区间，量化各特征对腐蚀速率的敏感性

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import seaborn as sns

# 设置可视化样式
plt.rcParams['font.sans-serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 12

# 1. 数据加载与预处理
def load_and_preprocess_data(file_path):
    data = pd.read_excel(file_path)
    X = data.iloc[:, :-1].values
    y = data.iloc[:, -1].values
    feature_names = data.columns[:-1].tolist()
    
    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    
    # 保存原始特征均值用于敏感性分析
    feature_means = np.mean(X, axis=0)  # 原始特征均值（未标准化）
    
    return X, y, X_scaled, scaler_X, feature_names, feature_means

# 2. 模型定义与训练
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

class ImprovedBNN(nn.Module):
    def __init__(self, input_size, hidden_size=64):
        super(ImprovedBNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.bn2 = nn.BatchNorm1d(hidden_size)
        self.mu = nn.Linear(hidden_size, 1)
        self.sigma = nn.Linear(hidden_size, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.temperature = nn.Parameter(torch.tensor(1.0))  # 不确定性校准参数

    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        mu = self.mu(x)
        sigma = torch.exp(self.sigma(x) / self.temperature)  # 确保sigma为正
        return mu, sigma

def train_bnn_model(X_train, y_train, input_size, epochs=300, batch_size=8):
    X_tensor = torch.FloatTensor(X_train)
    y_tensor = torch.FloatTensor(y_train).unsqueeze(1)
    
    # 划分训练集和验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_tensor, y_tensor, test_size=0.2, random_state=42
    )
    
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    model = ImprovedBNN(input_size)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    
    # 带覆盖率约束的损失函数
    def loss_function(y_true, mu, sigma):
        mse_loss = torch.mean((y_true - mu) **2)
        uncertainty_loss = torch.mean(torch.log(sigma) + (y_true - mu)** 2 / (2 * sigma**2))  # 负对数似然
        # 覆盖率惩罚项（鼓励95%置信区间覆盖真实值）
        lower = mu - 1.96 * sigma
        upper = mu + 1.96 * sigma
        coverage = torch.mean(((y_true >= lower) & (y_true <= upper)).float())
        coverage_loss = torch.abs(coverage - 0.95)  # 偏离目标覆盖率的惩罚
        return mse_loss + 0.1 * uncertainty_loss + 0.1 * coverage_loss
    
    # 训练过程
    best_val_loss = float('inf')
    patience = 20
    counter = 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            mu, sigma = model(batch_X)
            loss = loss_function(batch_y, mu, sigma)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # 验证集评估
        model.eval()
        with torch.no_grad():
            val_mu, val_sigma = model(X_val)
            val_loss = loss_function(y_val, val_mu, val_sigma).item()
        
        # 早停策略
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = model.state_dict()
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss/len(train_loader):.4f}, Val Loss: {val_loss:.4f}")
    
    model.load_state_dict(best_model)
    return model

# 3. 控制变量法生成扰动样本
def generate_perturbed_samples(X_original, feature_idx, feature_mean, scale=0.1):
    """
    固定其他特征为均值，仅让目标特征在±10%范围内波动
    :param X_original: 原始数据集（未标准化）
    :param feature_idx: 目标特征索引
    :param feature_mean: 所有特征的均值（用于固定其他特征）
    :param scale: 波动幅度（±10%）
    :return: 扰动样本（原始尺度和标准化尺度）、扰动比例
    """
    # 生成11个均匀分布的扰动点（从-10%到+10%）
    perturbations = np.linspace(-scale, scale, 11)
    perturbed_samples = []
    
    for p in perturbations:
        sample = feature_mean.copy()  # 其他特征固定为均值
        # 目标特征按比例扰动
        sample[feature_idx] = feature_mean[feature_idx] * (1 + p)
        perturbed_samples.append(sample)
    
    return np.array(perturbed_samples), perturbations

# 4. 模型预测与敏感性分析
def analyze_feature_sensitivity(etr_model, bnn_model, scaler, 
                                X_original, feature_names, feature_means, scale=0.1):
    """分析每个特征的敏感性，返回敏感性指标"""
    sensitivity_results = []
    input_size = len(feature_names)
    
    for idx, feature in enumerate(feature_names):
        print(f"分析特征敏感性: {feature} ({idx+1}/{len(feature_names)})")
        
        # 生成扰动样本（仅当前特征波动）
        perturbed_samples, perturbations = generate_perturbed_samples(
            X_original, idx, feature_means, scale
        )
        
        # 标准化扰动样本
        perturbed_scaled = scaler.transform(perturbed_samples)
        
        # ETR模型预测
        etr_pred, etr_std = etr_predict_with_uncertainty(etr_model, perturbed_scaled)
        
        # BNN模型预测
        bnn_mu, bnn_sigma = bnn_predict_with_uncertainty(bnn_model, perturbed_scaled)
        
        # 计算敏感性指标
        # 1. 预测值变化幅度（最大值-最小值）
        etr_range = np.max(etr_pred) - np.min(etr_pred)
        bnn_range = np.max(bnn_mu) - np.min(bnn_mu)
        
        # 2. 预测值与特征扰动的相关性（绝对值越大越敏感）
        etr_corr = np.abs(np.corrcoef(perturbations, etr_pred)[0, 1])
        bnn_corr = np.abs(np.corrcoef(perturbations, bnn_mu)[0, 1])
        
        # 3. 不确定性变化幅度（反映模型对该特征扰动的置信度变化）
        etr_uncertainty_range = np.max(etr_std) - np.min(etr_std)
        bnn_uncertainty_range = np.max(bnn_sigma) - np.min(bnn_sigma)
        
        # 保存结果
        sensitivity_results.append({
            'feature': feature,
            'etr': {
                'predictions': etr_pred,
                'uncertainty': etr_std,
                'range': etr_range,
                'correlation': etr_corr,
                'uncertainty_range': etr_uncertainty_range
            },
            'bnn': {
                'predictions': bnn_mu,
                'uncertainty': bnn_sigma,
                'range': bnn_range,
                'correlation': bnn_corr,
                'uncertainty_range': bnn_uncertainty_range
            },
            'perturbations': perturbations
        })
        
        # 可视化当前特征的敏感性
        plot_feature_sensitivity(
            feature, perturbations, 
            etr_pred, etr_std, 
            bnn_mu, bnn_sigma
        )
    
    # 汇总敏感性排序
    summarize_sensitivity(sensitivity_results)
    return sensitivity_results

# 5. 预测函数
def etr_predict_with_uncertainty(model, X):
    """ETR模型预测及不确定性估计（树间差异）"""
    tree_preds = np.array([tree.predict(X) for tree in model.estimators_])
    y_pred = np.mean(tree_preds, axis=0)
    y_std = np.std(tree_preds, axis=0)  # 用树间标准差表示不确定性
    return y_pred, y_std

def bnn_predict_with_uncertainty(model, X):
    """BNN模型预测及不确定性估计"""
    model.eval()
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X)
        mu, sigma = model(X_tensor)
        return mu.numpy().flatten(), sigma.numpy().flatten()

# 6. 可视化函数
def plot_feature_sensitivity(feature, perturbations, etr_pred, etr_std, bnn_pred, bnn_std):
    """绘制单个特征的敏感性分析图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f'Feature sensitivity analysis: {feature}', fontsize=14)
    
    # 绘制预测值随特征扰动的变化
    ax1.set_title('Change in corrosion rate prediction')
    ax1.plot(perturbations * 100, etr_pred, 'b-', marker='o', label='ETR prediction')
    ax1.fill_between(
        perturbations * 100,
        etr_pred - 1.96 * etr_std,
        etr_pred + 1.96 * etr_std,
        color='blue', alpha=0.2, label='ETR 95% confidence interval'
    )
    
    ax1.plot(perturbations * 100, bnn_pred, 'r-', marker='s', label='ImprovedBNN prediction')
    ax1.fill_between(
        perturbations * 100,
        bnn_pred - 1.96 * bnn_std,
        bnn_pred + 1.96 * bnn_std,
        color='red', alpha=0.2, label='BNN 95% confidence interval'
    )
    
    ax1.set_xlabel(f'{feature} fluctuation ratio (%)')
    ax1.set_ylabel('Corrosion rate prediction (mm/a)')
    ax1.axvline(x=0, color='k', linestyle='--', alpha=0.3)  # 原始值参考线
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # 绘制不确定性随特征扰动的变化
    ax2.set_title('Uncertainty changes prediction')
    ax2.plot(perturbations * 100, etr_std, 'b-', marker='o', label='ETR STD')
    ax2.plot(perturbations * 100, bnn_std, 'r-', marker='s', label='ImprovedBNN STD')
    ax2.set_xlabel(f'{feature} fluctuation ratio (%)')
    ax2.set_ylabel('Prediction STD (mm/a)')
    ax2.axvline(x=0, color='k', linestyle='--', alpha=0.3)
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])  # 预留suptitle空间
    plt.show()

def summarize_sensitivity(results):
    """汇总所有特征的敏感性指标并排序"""
    summary = []
    for res in results:
        summary.append({
            'feature': res['feature'],
            'etr_range': res['etr']['range'],
            'etr_correlation': res['etr']['correlation'],
            'bnn_range': res['bnn']['range'],
            'bnn_correlation': res['bnn']['correlation']
        })
    
    # 转换为DataFrame并按敏感性排序
    df = pd.DataFrame(summary)
    
    # 归一化敏感性指标（便于对比）
    df['etr_sensitivity'] = df['etr_range'] / df['etr_range'].max()
    df['bnn_sensitivity'] = df['bnn_range'] / df['bnn_range'].max()
    
    # 按ETR敏感性排序
    df_sorted = df.sort_values('etr_sensitivity', ascending=False)
    
    # 可视化敏感性排序
    plt.figure(figsize=(12, 6))
    x = np.arange(len(df_sorted))
    width = 0.35
    
    plt.bar(x - width/2, df_sorted['etr_sensitivity'], width, label='ETR sensitivity')
    plt.bar(x + width/2, df_sorted['bnn_sensitivity'], width, label='ImprovedBNN sensitivity')
    
    plt.xlabel('features')
    plt.ylabel('Normalised sensitivity (higher is more sensitive)')
    plt.title('The sensitivity ranking of each feature to the corrosion rate')
    plt.xticks(x, df_sorted['feature'], rotation=45, ha='right')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    print("\n特征敏感性汇总（按ETR排序）:")
    print(df_sorted[['feature', 'etr_range', 'bnn_range', 'etr_correlation', 'bnn_correlation']].round(4))

# 7. 主函数
def main(file_path):
    # 1. 数据加载
    X_original, y, X_scaled, scaler, feature_names, feature_means = load_and_preprocess_data(file_path)
    
    # 2. 划分训练集
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    # 3. 训练模型
    print("训练Extra Trees模型...")
    etr_model = train_etr_model(X_train, y_train)
    
    print("训练改进BNN模型...")
    bnn_model = train_bnn_model(X_train, y_train, input_size=X_train.shape[1])
    
    # 4. 特征敏感性分析（控制变量法）
    print("开始特征敏感性分析...")
    sensitivity_results = analyze_feature_sensitivity(
        etr_model, bnn_model, scaler,
        X_original, feature_names, feature_means,
        scale=0.1  # ±10%波动
    )
    
    return sensitivity_results

if __name__ == "__main__":
    data_path = "data-num-english-9D.xlsx"  # 替换为实际数据路径
    results = main(data_path)
