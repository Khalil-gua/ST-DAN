from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
import torch
from .config import Config
import pandas as pd

cfg = Config()

class WeatherDataset(Dataset):
    def __init__(self, data, mode='train'):
        self.mode = mode
        self.scaler = StandardScaler()
        self.data = self.preprocess(data)

    def preprocess(self, data):
        # 确保使用正确的DateTime列名
        data['DateTime'] = pd.to_datetime(data['DateTime'])  # 非DataTime
        data['hour'] = data['DateTime'].dt.hour
        data['doy'] = data['DateTime'].dt.dayofyear

        features = ['AirTem', 'WindSpeed', 'Wave', 'Pressure', 'Rainfall', 'hour', 'doy']
        if self.mode == 'train':
            self.scaler.fit(data[features])
        scaled = self.scaler.transform(data[features])
        return torch.FloatTensor(scaled)

    def __len__(self):
        return len(self.data) - cfg.seq_length - cfg.pred_length + 1

    def __getitem__(self, idx):
        x = self.data[idx:idx + cfg.seq_length]
        y = self.data[idx + cfg.seq_length, cfg.target_idx]
        return x, y