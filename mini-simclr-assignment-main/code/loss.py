"""
NT-Xent Loss (Normalized Temperature-scaled Cross Entropy)

SimCLR 论文中的对比学习损失函数。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NTXentLoss(nn.Module):
    """
    NT-Xent Loss

    对 batch 内 2N 个增强样本计算对比损失。
    正样本为同一张原图的两种增强视图，其余 2N-2 个为负样本。
    """

    def __init__(self, temperature=0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_i, z_j):
        """
        Args:
            z_i: 第一批增强视图 [N, D] (已 L2 归一化)
            z_j: 第二批增强视图 [N, D] (已 L2 归一化)
        Returns:
            loss: 标量损失值
        """
        batch_size = z_i.shape[0]  # N

        # ============================================
        # 第1步：将 z_i 和 z_j 拼接成 2N 个样本
        # ============================================
        #  shape: [2N, D]
        representations = torch.cat([z_i, z_j], dim=0)

        # ============================================
        # 第2步：计算 2N 个样本两两之间的 cosine similarity
        # ============================================
        # 因为 z 已经 L2 归一化了，cosine similarity = z @ z.T
        # shape: [2N, 2N]
        similarity_matrix = representations @ representations.T

        # ============================================
        # 第3步：去掉自己与自己的相似度（对角线）
        # ============================================
        # 创建一个对角线为 -inf 的 mask
        mask = torch.eye(2 * batch_size, device=z_i.device, dtype=torch.bool)
        # 将对角线（自己和自己）设为 -inf，让 softmax 忽略它
        similarity_matrix = similarity_matrix.masked_fill(mask, float('-inf'))

        # ============================================
        # 第4步：确定正样本位置
        # ============================================
        # 第 i 个样本的正样本是第 i+N 个（偏移 batch_size）
        # 对 z_i 中的样本 (0 到 N-1)，正样本在 z_j 中 (N 到 2N-1)
        # 反之亦然
        # 正样本标签就是每个样本对应的正样本索引
        positives = torch.arange(2 * batch_size, device=z_i.device)
        # 前 N 个的正样本在 N 到 2N-1，后 N 个的正样本在 0 到 N-1
        positives = torch.cat([
            positives[batch_size:],   # 0 → N，  正样本在 N:2N
            positives[:batch_size]    # N → 2N-1，正样本在 0:N
        ])  # shape: [2N]
        # 举例：batch_size=2 时
        # 正样本标签 = [2, 3, 0, 1]
        # 意思: 样本0的正样本在索引2, 样本1的正样本在索引3
        #       样本2的正样本在索引0, 样本3的正样本在索引1

        # ============================================
        # 第5步：计算 cross entropy loss
        # ============================================
        # 用 temperature 缩放
        # shape: [2N, 2N]
        logits = similarity_matrix / self.temperature

        # CrossEntropyLoss 的输入: [2N, 2N] logits, [2N] 正样本标签
        loss = F.cross_entropy(logits, positives)

        return loss
