
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
import torch.optim as optim

# 读取Excel文件
data = pd.read_excel('data-num-english-9D.xlsx')

# 提取特征和目标变量
X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

# 数据标准化
from sklearn.preprocessing import StandardScaler
scaler_X = StandardScaler()
X = scaler_X.fit_transform(X)

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 转换为PyTorch张量
X_train_tensor = torch.FloatTensor(X_train)
y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
X_test_tensor = torch.FloatTensor(X_test)
y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1)

# 创建数据集和数据加载器
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)

## 定义贝叶斯网络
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
        sigma = torch.exp(self.sigma_head(x))  # 使用指数函数确保sigma为正
        return mu, sigma

# 定义模型
input_size = X_train.shape[1]
hidden_size = 32
model = BayesianNet(input_size, hidden_size)

# 定义损失函数和优化器
lambda_value = 0.1  # 不确定性正则化系数
optimizer = optim.Adam(model.parameters(), lr=0.001)

def custom_loss(y_true, mu, sigma):
    mse_loss = torch.mean((y_true - mu) ** 2)
    uncertainty_loss = torch.mean(sigma ** 2)
    return mse_loss + lambda_value * uncertainty_loss

# 模型训练
num_epochs = 100
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        mu, sigma = model(batch_X)
        loss = custom_loss(batch_y, mu, sigma)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    # 打印每轮的平均损失
    if (epoch + 1) % 10 == 0:  # 每10轮打印一次
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.6f}')

# 模型评估
model.eval()
with torch.no_grad():
    mu_pred, sigma_pred = model(X_test_tensor)
    test_mse = torch.mean((y_test_tensor - mu_pred) ** 2).item()
    print(f'Test MSE: {test_mse}')

    # 计算校准误差（简化示例，实际可按更严格方式计算）
    lower_bound = mu_pred - 1.96 * sigma_pred
    upper_bound = mu_pred + 1.96 * sigma_pred
    within_interval = ((y_test_tensor >= lower_bound) & (y_test_tensor <= upper_bound)).float()
    calibration_error = torch.abs(0.95 - torch.mean(within_interval)).item()
    print(f'Calibration Error: {calibration_error}')

    # 计算尖锐度（预测区间平均宽度）
    sharpness = torch.mean(upper_bound - lower_bound).item()
    print(f'Sharpness: {sharpness}')

## 结果可视化
import matplotlib.pyplot as plt

# 对测试集进行预测
model.eval()
with torch.no_grad():
    mu_pred, sigma_pred = model(X_test_tensor)

# 转换为numpy数组
mu_pred_np = mu_pred.numpy().flatten()
sigma_pred_np = sigma_pred.numpy().flatten()
y_test_np = y_test_tensor.numpy().flatten()

# 绘制预测结果和不确定性区间
plt.figure(figsize=(10, 6))
plt.plot(y_test_np, label='True Values', color='blue')
plt.plot(mu_pred_np, label='Predicted Values', color='red')
plt.fill_between(np.arange(len(y_test_np)), mu_pred_np - 1.96 * sigma_pred_np, mu_pred_np + 1.96 * sigma_pred_np,
                 alpha=0.2, color='red', label='95% Confidence Interval')
plt.xlabel('Sample Index')
plt.ylabel('Corrosion Rate')
plt.title('Corrosion Rate Prediction with Uncertainty')
plt.legend()
plt.show()