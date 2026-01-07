# config.py
class Config:
    def __init__(self, **kwargs):
        # 数据参数
        self.seq_length = kwargs.get('seq_length', 24)
        self.pred_length = kwargs.get('pred_length', 1)
        self.train_ratio = kwargs.get('train_ratio', 0.8)
        self.target_idx = kwargs.get('target_idx', 0)

        # 模型参数
        self.input_size = kwargs.get('input_size', 7)
        self.hidden_size = kwargs.get('hidden_size', 256)
        self.nhead = kwargs.get('nhead', 8)
        self.n_layers = kwargs.get('n_layers', 4)
        self.dropout = kwargs.get('dropout', 0.1)
        self.phy_mask = kwargs.get('phy_mask', [
            [1, 1, 0, 1, 0],  # AirTem
            [1, 1, 1, 0, 0],  # WindSpeed
            [0, 1, 1, 0, 0],  # Wave
            [1, 0, 0, 1, 1],  # Pressure
            [0, 0, 0, 1, 1]  # Rainfall
        ])

        # 训练参数
        self.batch_size = kwargs.get('batch_size', 64)
        self.lr = kwargs.get('lr', 1e-4)
        self.epochs = kwargs.get('epochs', 100)
        self.grad_clip = kwargs.get('grad_clip', 1.0)

        # 路径参数
        self.train_path = kwargs.get('train_path', "data/train.csv")
        self.test_path = kwargs.get('test_path', "data/test.csv")
        self.gt_path = kwargs.get('gt_path', "data/test_GT.csv")