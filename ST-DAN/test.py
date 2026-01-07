import pandas as pd
import numpy as np
import torch
from model.dataset import WeatherDataset
from sklearn.metrics import mean_squared_error, r2_score
from model.model import ST_DAN
from model.config import Config
import matplotlib.pyplot as plt
from train import identify_anomaly_segments

cfg = Config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def test():
    # 加载模型
    model = ST_DAN().to(device)
    model.load_state_dict(torch.load("best_model.pth", weights_only=True))
    model.eval()

    # 处理测试数据
    test_data = pd.read_csv(cfg.test_path)
    gt_data = pd.read_csv(cfg.gt_path)

    # 新增步骤：填充缺失值
    test_data['AirTem'] = test_data['AirTem'].fillna(method='ffill').fillna(method='bfill')

    # 添加时间特征
    test_data['DateTime'] = pd.to_datetime(test_data['DateTime'])
    test_data['hour'] = test_data['DateTime'].dt.hour
    test_data['doy'] = test_data['DateTime'].dt.dayofyear

    # 数据预处理
    dataset = WeatherDataset(pd.read_csv(cfg.train_path), 'train')

    # 获取标准化后的测试数据
    features = ['AirTem', 'WindSpeed', 'Wave', 'Pressure', 'Rainfall', 'hour', 'doy']
    test_values = dataset.scaler.transform(test_data[features])

    # 获取所有异常点索引（item=1或2）
    # 分离两类异常点索引
    all_anomaly_indices = test_data[test_data['item'] > 0].index.tolist()
    # 空缺值(item=1)和异常值(item=2)分离处理
    missing_indices = test_data[test_data['item'] == 1].index.tolist()  # 空缺值
    outlier_indices = test_data[test_data['item'] == 2].index.tolist()  # 异常值

    # 分别识别连续异常段
    missing_segments = identify_anomaly_segments(missing_indices)
    outlier_segments = identify_anomaly_segments(outlier_indices)
    print(f"识别到 {len(missing_segments)} 个空缺值段和 {len(outlier_segments)} 个异常值段")

    # 创建可修改的副本
    repaired_seq = test_values.copy()

    # ===== 第一轮：正向修复（从前往后）=====
    print(f"开始正向修复: {len(missing_indices)}个空缺值, {len(outlier_indices)}个异常值...")
    with torch.no_grad():
        # 同时处理空缺值(item=1)和异常值(item=2)的正向修复
        for idx in missing_indices + outlier_indices:
            # 构建输入窗口 (t-seq 到 t-1) - 不包含当前点
            start = max(0, idx - cfg.seq_length)
            end = idx
            seq = repaired_seq[start:end]

            # 序列填充（前面不足补0）
            if len(seq) < cfg.seq_length:
                pad_len = cfg.seq_length - len(seq)
                padded_seq = np.pad(seq, ((pad_len, 0), (0, 0)), mode='constant', constant_values=0)
            else:
                padded_seq = seq[-cfg.seq_length:]

            # 转换为张量
            x = torch.FloatTensor(padded_seq).unsqueeze(0).to(device)

            # 预测并更新序列
            pred = model(x).item()
            repaired_seq[idx, cfg.target_idx] = pred

    # # ===== 第二轮：仅修复空缺值（从后往前）=====
    print(f"开始逆向修复: {len(missing_indices)}个空缺值...")
    with torch.no_grad():
        # 只处理空缺值(item=1)的逆向修复与融合
        for idx in reversed(missing_indices):
            # 构建逆向输入窗口 (t+1 到 t+seq)
            start = idx + 1
            end = idx + cfg.seq_length + 1
            future_window = repaired_seq[start:end]

            # 序列填充（后面不足补0）
            if len(future_window) < cfg.seq_length:
                pad_len = cfg.seq_length - len(future_window)
                padded_future = np.pad(future_window, ((0, pad_len), (0, 0)), mode='constant')
            else:
                padded_future = future_window[:cfg.seq_length]

            # 时间倒序：使其变为从未来到过去
            reversed_seq = np.flip(padded_future, axis=0).copy()

            # 转换张量
            x_rev = torch.FloatTensor(reversed_seq).unsqueeze(0).to(device)

            # 逆向预测
            rev_pred = model(x_rev).item()

            # 空缺值修复策略：动态权重融合正向和逆向预测
            forward_pred = repaired_seq[idx, cfg.target_idx]

            # 获取当前索引在连续段中的位置信息
            segment_info = missing_segments.get(idx, {})
            segment_length = segment_info.get('segment_length', 1)
            position_in_segment = segment_info.get('position_in_segment', 0)

            # 动态权重计算：越靠前的数据越依赖正向预测，越靠后越依赖逆向预测
            if segment_length > 1:
                # 权重从0.2到0.8线性变化
                reverse_weight = 0.1 + 0.8 * (position_in_segment / (segment_length - 1))
            else:
                # 单个点的段，保持默认权重
                reverse_weight = 0.5

            fused_pred = reverse_weight * rev_pred + (1 - reverse_weight) * forward_pred
            repaired_seq[idx, cfg.target_idx] = fused_pred

    # # ===== 异常值逆向修复部分 =====
    print(f"开始异常值逆向修复: {len(outlier_indices)}个异常值...")
    with torch.no_grad():
        for idx in outlier_indices:
            # 构建逆向输入窗口 (t+1 到 t+seq)
            start = idx + 1
            end = idx + cfg.seq_length + 1
            future_window = repaired_seq[start:end]

            # 序列填充（后面不足补0）
            if len(future_window) < cfg.seq_length:
                pad_len = cfg.seq_length - len(future_window)
                padded_future = np.pad(future_window, ((0, pad_len), (0, 0)), mode='constant')
            else:
                padded_future = future_window[:cfg.seq_length]

            # 时间倒序：使其变为从未来到过去
            reversed_seq = np.flip(padded_future, axis=0).copy()

            # 转换张量
            x_rev = torch.FloatTensor(reversed_seq).unsqueeze(0).to(device)

            # 逆向预测
            rev_pred = model(x_rev).item()

            # 异常值专用修复策略：逆向权重更高
            forward_pred = repaired_seq[idx, cfg.target_idx]
            # 异常值修复权重（逆向权重更高）
            reverse_weight = 0.2  # 异常值更依赖后续数据
            fused_pred = reverse_weight * rev_pred + (1 - reverse_weight) * forward_pred
            repaired_seq[idx, cfg.target_idx] = fused_pred

    # 反标准化得到最终结果
    repaired = test_data.copy()
    for idx in range(len(repaired)):
        # 反标准化处理
        dummy = np.zeros((1, cfg.input_size))
        dummy[0, :] = repaired_seq[idx]
        denormalized = dataset.scaler.inverse_transform(dummy)
        # 保留一位小数
        repaired.at[idx, 'AirTem'] = round(denormalized[0, cfg.target_idx], 1)

    # 评估
    y_true = gt_data['AirTem']
    y_pred = repaired['AirTem']

    # 计算指标
    mae = np.abs(y_pred - y_true).mean()
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    print(f"测试结果 (双向融合后):")
    print(f"Test MAE: {mae:.4f}")
    print(f"Test MSE: {mse:.4f}")
    print(f"Test RMSE: {rmse:.4f}")
    print(f"Test R²: {r2:.4f}")

    # 绘制对比图（仅显示最后300行）
    plt.figure(figsize=(15, 6))
    dates = pd.to_datetime(test_data['DateTime'])
    # 截取最后300行数据
    display_range = slice(-300, None) if len(test_data) > 300 else slice(0, None)
    display_dates = dates[display_range]
    display_true = y_true[display_range]
    display_pred = y_pred[display_range]

    # 绘制主曲线
    plt.plot(display_dates, display_true,
             label='Ground Truth',
             color='tab:blue',
             linewidth=1.5)
    plt.plot(display_dates, display_pred,
             label='Repaired',
             color='tab:red',
             linestyle='--',
             linewidth=1.2,
             alpha=0.8)

    # 高亮显示范围内的所有异常点（item=1和2）
    all_anomaly_indices = test_data[test_data['item'] > 0].index
    last_n_indices = test_data.index[display_range]
    valid_anomalies = [idx for idx in all_anomaly_indices if idx in last_n_indices]
    anomaly_dates = dates[valid_anomalies]
    anomaly_values = y_true[valid_anomalies]

    # 添加异常点标记（不同颜色区分不同类型）
    for idx in valid_anomalies:
        if test_data.loc[idx, 'item'] == 1:
            plt.scatter(dates[idx], y_true[idx],
                        color='tab:orange', s=50, zorder=3,
                        label='item=1 Points' if idx == valid_anomalies[0] else "",
                        edgecolors='black', alpha=0.5)
        else:  # item=2
            plt.scatter(dates[idx], y_true[idx],
                        color='tab:purple', s=50, zorder=3,
                        label='item=2 Points' if idx == valid_anomalies[0] else "",
                        edgecolors='black', alpha=0.5)

    # 保持原有格式设置
    plt.title('Air Temperature: Ground Truth vs Repaired Values (Last 300 Samples)')
    plt.xlabel('DateTime')
    plt.ylabel('Air Temperature (°C)')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 自动调整时间轴格式
    plt.gcf().autofmt_xdate()

    # 保存图片
    plt.savefig('ST-DAN_bi_result.png', bbox_inches='tight', dpi=300)
    plt.close()

    # 保存修复结果
    repaired = repaired[['DateTime', 'AirTem', 'WindSpeed', 'Wave', 'Pressure', 'Rainfall', 'item']]
    repaired.to_csv("repaired_results.csv", index=False, float_format='%.1f')  # 统一保留1位小数