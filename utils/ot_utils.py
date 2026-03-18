import torch
import torch.nn as nn
import torch.nn.functional as F


class OptimalTransport(nn.Module):
    def __init__(self, eps=10.0, max_iter=100, reduction='mean'):
        super().__init__()
        # 使用更大的 eps 值以避免数值下溢
        self.eps = max(eps, 1.0)
        self.max_iter = max_iter
        self.reduction = reduction

    def forward(self, x, y, cost_matrix=None):
        """
        计算两组样本之间的最优传输计划和Wasserstein距离

        Args:
            x: 源样本 [batch_size, feature_dim]
            y: 目标样本 [batch_size, feature_dim]
            cost_matrix: 可选的成本矩阵

        Returns:
            P: 最优传输计划 [batch_size, batch_size]
            W: Wasserstein距离
        """
        # 计算成本矩阵 (如果未提供)
        if cost_matrix is None:
            x_expand = x.unsqueeze(1)  # [batch_size, 1, feature_dim]
            y_expand = y.unsqueeze(0)  # [1, batch_size, feature_dim]
            cost_matrix = torch.sum((x_expand - y_expand) ** 2, dim=2)  # [batch_size, batch_size]

        # Sinkhorn算法
        batch_size = x.size(0)
        K = torch.exp(-cost_matrix / self.eps)

        # 初始化边际分布
        a = torch.ones(batch_size, device=x.device) / batch_size
        b = torch.ones(batch_size, device=x.device) / batch_size

        # Sinkhorn迭代
        u = torch.ones_like(a)
        for _ in range(self.max_iter):
            v = b / (K.T @ u + 1e-8)
            u = a / (K @ v + 1e-8)

        # 计算传输计划
        P = torch.diag(u) @ K @ torch.diag(v)

        # 计算Wasserstein距离
        W = torch.sum(P * cost_matrix)

        if self.reduction == 'mean':
            W = W / batch_size

        return P, W
