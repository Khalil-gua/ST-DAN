import torch
import torch.nn as nn
import numpy as np
from .config import Config

cfg = Config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 模型组件
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class PhysicsAwareGAT(nn.Module):
    """专注于处理空间特征（气象变量之间的关系）"""

    def __init__(self):
        super().__init__()
        self.adaptive_mask = AdaptivePhyMask()
        # 只处理气象特征，不处理时间特征
        self.feature_fc = nn.Sequential(
            nn.Linear(5, cfg.hidden_size),
            nn.ReLU(),
            nn.Linear(cfg.hidden_size, cfg.hidden_size)
        )

    def forward(self, x):
        # 只提取前5个特征（气象特征）
        weather_feats = x[:, :, :5]

        batch_size, seq_len, _ = weather_feats.size()
        adj = self.adaptive_mask().unsqueeze(0).repeat(batch_size, seq_len, 1, 1)
        spatial = torch.matmul(adj, weather_feats.unsqueeze(-1)).squeeze(-1)

        spatial = self.feature_fc(spatial)

        # 将空间特征调整到适合时间特征融合的形状
        return spatial.view(batch_size, seq_len, -1)  # 确保形状为(batch_size, seq_len, hidden_size)


class AdaptivePhyMask(nn.Module):
    """可学习的物理关系矩阵"""

    def __init__(self):
        super().__init__()
        # 初始化基于物理先验
        base_mask = torch.tensor(cfg.phy_mask).float()
        self.mask = nn.Parameter(base_mask.to(device))

        # 物理约束（禁止完全无关的连接）
        self.constraint_mask = torch.tensor(cfg.phy_mask).bool().to(device)

    def forward(self):
        # 应用约束并正则化
        masked = self.mask * self.constraint_mask
        return torch.sigmoid(masked) * 2  # 限制在0~2之间


class ST_DAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial_encoder = PhysicsAwareGAT()
        self.temporal_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=cfg.hidden_size,
                nhead=cfg.nhead,
                dim_feedforward=cfg.hidden_size * 4,
                dropout=cfg.dropout,
                batch_first=True
            ), num_layers=cfg.n_layers
        )
        self.pos_encoder = PositionalEncoding(cfg.hidden_size)

        # 时间链路专用投影层
        self.temp_proj = nn.Linear(3, cfg.hidden_size)

        # 门控融合网络
        self.gate_fc1 = nn.Linear(cfg.hidden_size * 2, cfg.hidden_size)  # W5
        self.gate_fc2 = nn.Linear(cfg.hidden_size, cfg.hidden_size)  # W6

        # 输出层
        self.output = nn.Linear(cfg.hidden_size, 1)

    def forward(self, x):
        # 空间链路
        spatial = self.spatial_encoder(x)  # (batch_size, seq_len, hidden_size)

        # 时间链路
        airtem = x[:, :, cfg.target_idx].unsqueeze(-1)
        time_feats = x[:, :, 5:]
        temporal_input = torch.cat([airtem, time_feats], dim=-1)
        projected = self.temp_proj(temporal_input)
        projected = self.pos_encoder(projected)
        temporal = self.temporal_encoder(projected)  # (batch_size, seq_len, hidden_size)

        # 门控融合机制
        concat_features = torch.cat([spatial, temporal], dim=-1)  # 拼接空间和时间特征

        # 计算门控向量g
        g = torch.sigmoid(self.gate_fc2(torch.relu(self.gate_fc1(concat_features))))

        # 使用门控向量进行加权融合
        fused = g * spatial + (1 - g) * temporal

        # 取最后一个时间步作为预测
        return self.output(fused[:, -1])
