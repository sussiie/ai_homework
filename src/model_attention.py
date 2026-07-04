"""
模型模块 - MultiRegionLSTM (带Attention)
"""
import torch
import torch.nn as nn
import config


class AttentionLayer(nn.Module):
    """注意力层 - 让模型关注重要的历史时间步"""
    def __init__(self, hidden_size):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, lstm_out):
        """
        Args:
            lstm_out: [batch, seq_len, hidden_size]
        Returns:
            context: [batch, hidden_size] 加权平均后的特征
        """
        attn_weights = self.attention(lstm_out)  # [batch, seq_len, 1]
        context = torch.sum(attn_weights * lstm_out, dim=1)  # [batch, hidden_size]
        return context


class MultiRegionLSTM(nn.Module):
    """
    多区域LSTM模型 + Attention

    架构：
    - 共享LSTM层：学习通用时序特征
    - Attention层：学习哪些时间步重要（替代只看最后时刻）
    - 区域Embedding：学习区域身份向量
    - 多输出头：每个区域独立的预测头
    """

    def __init__(self, input_size=2, hidden_size=256, num_layers=2,
                 embedding_dim=32, num_regions=5, output_size=72):
        super(MultiRegionLSTM, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # 共享LSTM层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )

        # Attention层
        self.attention = AttentionLayer(hidden_size)

        # 区域Embedding
        self.region_embedding = nn.Embedding(num_regions, embedding_dim)

        # 区域专属输出头
        self.region_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size + embedding_dim, hidden_size),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_size, output_size)
            )
            for _ in range(num_regions)
        ])

    def forward(self, x, region_ids):
        """
        Args:
            x: [batch, seq_len, input_size] 输入序列
            region_ids: [batch] 区域ID

        Returns:
            output: [batch, output_size] 预测值
        """
        # LSTM特征提取
        lstm_out, (h_n, c_n) = self.lstm(x)
        # lstm_out: [batch, seq_len, hidden_size]

        # 使用Attention加权（替代原来只看last_output）
        context = self.attention(lstm_out)  # [batch, hidden_size]

        # 区域嵌入
        region_emb = self.region_embedding(region_ids)  # [batch, embedding_dim]

        # 拼接Attention输出和区域嵌入
        combined = torch.cat([context, region_emb], dim=1)  # [batch, hidden_size + embedding_dim]

        # 通过对应区域的输出头
        outputs = []
        for i, region_id in enumerate(region_ids):
            output = self.region_heads[region_id](combined[i:i+1])
            outputs.append(output)

        output = torch.cat(outputs, dim=0)  # [batch, output_size]

        return output


def create_model():
    """创建模型实例"""
    model = MultiRegionLSTM(
        input_size=config.INPUT_FEATURES,
        hidden_size=config.HIDDEN_SIZE,
        num_layers=config.NUM_LAYERS,
        embedding_dim=config.EMBEDDING_DIM,
        num_regions=config.NUM_REGIONS,
        output_size=config.OUTPUT_WINDOW
    )
    return model
