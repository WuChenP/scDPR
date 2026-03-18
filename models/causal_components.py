import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class CausalGraphLearner(nn.Module):
    def __init__(self, input_dim, hidden_dim, sparsity_weight=0.1, scale_factor=0.1):
        super().__init__()
        self.adj_matrix = nn.Parameter(torch.zeros(input_dim, input_dim))
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )
        self.sparsity_weight = sparsity_weight
        self.scale_factor = scale_factor

    def forward(self, x):
        # 应用数值稳定的sigmoid并确保对角线为0
        adj = torch.sigmoid(torch.clamp(self.adj_matrix, min=-10, max=10)) * (
                1 - torch.eye(self.adj_matrix.shape[0], device=self.adj_matrix.device))

        # 添加稀疏性约束
        adj = adj * (torch.abs(adj) > self.sparsity_weight).float()

        # 缩放因果效应以避免数值过大
        causal_effect = torch.matmul(x, adj) * self.scale_factor

        # 检查并处理NaN值
        if torch.isnan(causal_effect).any():
            causal_effect = torch.nan_to_num(causal_effect, nan=0.0, posinf=1e6, neginf=-1e6)

        # 应用fc层
        fc_output = self.fc(causal_effect)
        if torch.isnan(fc_output).any():
            fc_output = torch.nan_to_num(fc_output, nan=0.0)

        # 限制输出范围
        result = x + torch.clamp(fc_output, min=-100, max=100)

        return result

    def get_dag_constraint_loss(self, lambda_dag=0.1):
        """计算DAG约束损失 - 使用简单的 L1 稀疏性约束作为 DAG 近似"""
        adj = torch.sigmoid(torch.clamp(self.adj_matrix, min=-5, max=5)) * (
                1 - torch.eye(self.adj_matrix.shape[0], device=self.adj_matrix.device))

        # 使用简单的 L1 稀疏性约束作为 DAG 的弱约束
        # 鼓励稀疏的邻接矩阵，间接促进 DAG 结构
        h_A = torch.sum(torch.abs(adj))

        return lambda_dag * h_A


class DoOperator(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, c_source, c_target, intervention_mask):
        """执行do-operation"""
        c_intervened = c_source * (1 - intervention_mask) + c_target * intervention_mask
        return x, c_intervened
