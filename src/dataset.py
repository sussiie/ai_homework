"""
数据集模块 - 用电量预测
"""
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
import config


class ElectricityDataset(Dataset):
    """
    用电量数据集

    数据格式：
    - 输入：[seq_len, input_features] 每时间步(用电量归一化值, 星期几(0-6))
    - 输出：[output_len] 未来output_window小时的用电量归一化值
    """

    def __init__(self, data_dict, input_window, output_window, region_scalers):
        """
        Args:
            data_dict: {region_id: DataFrame} 区域数据
            input_window: 输入序列长度（小时）
            output_window: 输出序列长度（小时）
            region_scalers: {region_id: StandardScaler} 区域归一化器
        """
        self.input_window = input_window
        self.output_window = output_window
        self.region_scalers = region_scalers

        # 构建样本列表
        self.samples = []
        self.regions = []

        for region_id, df in data_dict.items():
            # 按时间排序
            df = df.sort_values("datetime").reset_index(drop=True)

            # 归一化用电量
            scaler = region_scalers[region_id]
            consumption = scaler.transform(df[["consumption"]])

            # 星期几 (0=周一, 6=周日)
            weekdays = df["datetime"].dt.weekday.values

            # 构建滑动窗口
            total_len = len(df)
            for i in range(total_len - input_window - output_window + 1):
                # 输入序列
                input_seq = np.zeros((input_window, 2))
                input_seq[:, 0] = consumption[i:i + input_window, 0]  # 用电量
                input_seq[:, 1] = weekdays[i:i + input_window] / 6.0  # 归一化星期

                # 目标序列
                target = consumption[i + input_window:i + input_window + output_window, 0]

                self.samples.append((input_seq, target))
                self.regions.append(region_id)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        input_seq, target = self.samples[idx]
        region_id = self.regions[idx]

        # 转为tensor
        input_tensor = torch.FloatTensor(input_seq)
        target_tensor = torch.FloatTensor(target)
        region_tensor = torch.LongTensor([region_id])

        return input_tensor, target_tensor, region_tensor


def load_and_preprocess_data():
    """
    加载并预处理所有区域数据

    数据存储结构：
    DATA_DIR/
    ├── r1/
    │   ├── file1.xlsx
    │   ├── file2.xlsx
    │   └── ...
    ├── r2/
    │   └── ...
    ...

    Returns:
        data_dict: {region_id: DataFrame}
        region_scalers: {region_id: StandardScaler}
    """
    data_dict = {}
    region_scalers = {}

    for i, region_id in enumerate(config.REGIONS):
        region_folder = os.path.join(config.DATA_DIR, region_id)

        # 读取该区域文件夹下所有Excel文件
        excel_files = [f for f in os.listdir(region_folder) if f.endswith(('.xlsx', '.xls'))]
        excel_files = sorted(excel_files)  # 按文件名排序，确保顺序一致

        dfs = []
        for file_name in excel_files:
            file_path = os.path.join(region_folder, file_name)

            # 读取Excel，跳过第二行（表头第一行作为列名，第二行是额外信息）
            df = pd.read_excel(file_path, skiprows=[1])

            # 解析时间
            df["datetime"] = pd.to_datetime(df["数据时间"])

            # 只保留时间和用电量列（正向有功(kWh)）
            df = df[["datetime", "正向有功(kWh)"]].copy()
            df.columns = ["datetime", "consumption"]

            # 转为数值（处理可能的非数值）
            df["consumption"] = pd.to_numeric(df["consumption"], errors="coerce")

            dfs.append(df)

        # 合并该区域所有Excel数据
        df = pd.concat(dfs, ignore_index=True)

        # 确保按时间排序
        df = df.sort_values("datetime").reset_index(drop=True)

        # 填充缺失值（线性插值）
        df["consumption"] = df["consumption"].interpolate(method="linear")

        data_dict[i] = df

        # 创建归一化器
        scaler = StandardScaler()
        scaler.fit(df[["consumption"]])
        region_scalers[i] = scaler

    return data_dict, region_scalers


def create_dataloaders(data_dict, region_scalers, batch_size=32):
    """
    创建训练、验证、测试数据加载器

    Returns:
        train_loader, val_loader, test_loader
    """
    from torch.utils.data import DataLoader

    # 按时间顺序分割
    train_samples = []
    val_samples = []
    test_samples = []

    for region_id, df in data_dict.items():
        # 创建临时样本列表
        temp_samples = []
        scaler = region_scalers[region_id]

        df_sorted = df.sort_values("datetime").reset_index(drop=True)
        consumption = scaler.transform(df_sorted[["consumption"]])
        weekdays = df_sorted["datetime"].dt.weekday.values
        hours = df_sorted["datetime"].dt.hour.values
        months = df_sorted["datetime"].dt.month.values

        n_samples = len(df_sorted) - config.INPUT_WINDOW - config.OUTPUT_WINDOW + 1

        for i in range(n_samples):
            input_seq = np.zeros((config.INPUT_WINDOW, 4))
            input_seq[:, 0] = consumption[i:i + config.INPUT_WINDOW, 0]  # 用电量
            input_seq[:, 1] = weekdays[i:i + config.INPUT_WINDOW] / 6.0  # 星期几
            input_seq[:, 2] = hours[i:i + config.INPUT_WINDOW] / 23.0    # 小时 (0-23 -> 0-1)
            input_seq[:, 3] = months[i:i + config.INPUT_WINDOW] / 12.0   # 月份 (1-12 -> 0-1)
            target = consumption[i + config.INPUT_WINDOW:i + config.INPUT_WINDOW + config.OUTPUT_WINDOW, 0]

            temp_samples.append((input_seq, target, region_id))

        # 按样本数量划分
        n = len(temp_samples)
        train_end = int(n * config.TRAIN_RATIO)
        val_end = int(n * (config.TRAIN_RATIO + config.VAL_RATIO))

        train_samples.extend(temp_samples[:train_end])
        val_samples.extend(temp_samples[train_end:val_end])
        test_samples.extend(temp_samples[val_end:])

    # 创建Dataset
    class SimpleDataset(Dataset):
        def __init__(self, samples):
            self.samples = samples

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            input_seq, target, region_id = self.samples[idx]
            return (torch.FloatTensor(input_seq),
                    torch.FloatTensor(target),
                    torch.LongTensor([region_id]))

    train_loader = DataLoader(SimpleDataset(train_samples), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(SimpleDataset(val_samples), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(SimpleDataset(test_samples), batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader
