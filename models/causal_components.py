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

        adj = torch.sigmoid(torch.clamp(self.adj_matrix, min=-10, max=10)) * (
                1 - torch.eye(self.adj_matrix.shape[0], device=self.adj_matrix.device))


        adj = adj * (torch.abs(adj) > self.sparsity_weight).float()

        causal_effect = torch.matmul(x, adj) * self.scale_factor

        if torch.isnan(causal_effect).any():
            causal_effect = torch.nan_to_num(causal_effect, nan=0.0, posinf=1e6, neginf=-1e6)

        fc_output = self.fc(causal_effect)
        if torch.isnan(fc_output).any():
            fc_output = torch.nan_to_num(fc_output, nan=0.0)

        result = x + torch.clamp(fc_output, min=-100, max=100)

        return result

    def get_dag_constraint_loss(self, lambda_dag=0.1):

        adj = torch.sigmoid(torch.clamp(self.adj_matrix, min=-5, max=5)) * (
                1 - torch.eye(self.adj_matrix.shape[0], device=self.adj_matrix.device))

        h_A = torch.sum(torch.abs(adj))

        return lambda_dag * h_A


class DoOperator(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, c_source, c_target, intervention_mask):
        c_intervened = c_source * (1 - intervention_mask) + c_target * intervention_mask
        return x, c_intervened
