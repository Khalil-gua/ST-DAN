import pandas as pd
import torch
from torch import nn
import torch.optim as optim
from model.config import Config
from torch.utils.data import DataLoader
from model.dataset import WeatherDataset
from model.model import ST_DAN

cfg = Config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 训练函数
def train():
    # 数据加载
    train_data = pd.read_csv(cfg.train_path)
    dataset = WeatherDataset(train_data, 'train')
    loader = DataLoader(dataset,
                        batch_size=cfg.batch_size,
                        shuffle=True,
                        pin_memory=True,  # 启用pin_memory
                        num_workers=4)  # 增加多线程

    # 模型初始化
    model = ST_DAN().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr)
    criterion = nn.L1Loss()

    # 训练循环
    model.train()
    for epoch in range(cfg.epochs):
        total_loss = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)  # 在此处转移数据
            y = y.to(device, non_blocking=True)

            pred = model(x)
            loss = criterion(pred.squeeze(), y)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1}/{cfg.epochs} | Loss: {total_loss / len(loader):.4f}")

    torch.save(model.state_dict(), "best_model.pth")
    return model


# 识别连续异常段
def identify_anomaly_segments(anomaly_indices):
    segments = {}  # 存储每个点在连续段中的位置信息
    current_segment = []

    # 遍历所有异常点索引（确保是有序的）
    sorted_indices = sorted(anomaly_indices)
    for idx in sorted_indices:
        if not current_segment:
            current_segment.append(idx)
        else:
            # 检查是否连续
            if idx == current_segment[-1] + 1:
                current_segment.append(idx)
            else:
                # 完成当前段，存储信息
                seg_start = current_segment[0]
                seg_length = len(current_segment)
                for pos, i in enumerate(current_segment):
                    segments[i] = {
                        'segment_start': seg_start,
                        'segment_length': seg_length,
                        'position_in_segment': pos
                    }
                # 开始新段
                current_segment = [idx]

    # 处理最后一段
    if current_segment:
        seg_start = current_segment[0]
        seg_length = len(current_segment)
        for pos, i in enumerate(current_segment):
            segments[i] = {
                'segment_start': seg_start,
                'segment_length': seg_length,
                'position_in_segment': pos
            }

    return segments
