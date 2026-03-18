import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from models.causal_components import CausalGraphLearner, DoOperator
from utils.ot_utils import OptimalTransport


class LatentCausalAnalyzer:
    def __init__(self, pgm_model, z_dim=None, device='cuda'):
        """
        用于分析潜在空间因果关系的独立模块

        Args:
            pgm_model: 训练好的PGM模型
            z_dim: 潜在空间维度，如果为None则从模型推断
            device: 计算设备
        """
        self.pgm_model = pgm_model
        self.pgm_model.eval()  # 设为评估模式
        self.device = device

        # 确定潜在空间维度
        if z_dim is None:
            self.z_dim = pgm_model.z_dim
        else:
            self.z_dim = z_dim

        # 初始化组件
        self.causal_graph = CausalGraphLearner(self.z_dim, hidden_dim=32)
        self.causal_graph.to(device)
        self.ot = OptimalTransport(eps=0.1, max_iter=100)
        self.do_operator = DoOperator()

        # 优化器
        self.optimizer = optim.Adam(self.causal_graph.parameters(), lr=0.001)

    def get_latent_representations(self, x, c):
        """使用PGM的get_latent方法获取潜在表示"""
        n = torch.zeros(x.size(0), self.pgm_model.n_dim, device=self.device)
        with torch.no_grad():
            latent = self.pgm_model.get_latent(x, c, n)
            # 处理可能的不同返回格式
            if isinstance(latent, dict) and 'mu' in latent:
                latent = latent['mu']
        return latent

    def train_causal_graph(self, x_source, x_target, c_source, c_target, epochs=100, lambda_dag=0.1):
        """训练潜在空间因果图"""
        # 获取潜在表示
        z_source = self.get_latent_representations(x_source, c_source)
        z_target = self.get_latent_representations(x_target, c_target)

        losses = []
        for epoch in range(epochs):
            self.optimizer.zero_grad()

            # 应用因果图
            z_transformed = self.causal_graph(z_source)

            # 计算最优传输损失
            P, W = self.ot(z_transformed, z_target)

            # DAG约束
            dag_loss = self.causal_graph.get_dag_constraint_loss(lambda_dag)

            # 总损失
            loss = W + dag_loss

            loss.backward()
            self.optimizer.step()

            losses.append(loss.item())

            if (epoch + 1) % 10 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs}, Loss: {loss.item():.4f}, W: {W.item():.4f}, DAG: {dag_loss.item():.4f}")

        return losses

    def generate_counterfactuals(self, x, c_source, c_target):
        """生成反事实样本"""
        # 获取潜在表示
        z = self.get_latent_representations(x, c_source)

        # 应用因果图生成反事实潜在表示
        z_cf = self.causal_graph(z)

        # 解码回原始空间
        with torch.no_grad():
            c_target_adapted = self.pgm_model.CombAdaptor(c_target)
            n = torch.zeros(x.size(0), self.pgm_model.n_dim, device=self.device)

            # 解码
            z_c = torch.cat([z_cf, c_target_adapted, n], 1)
            x_cf = self.pgm_model.decoder(z_c)

        return x_cf, z_cf

    def estimate_causal_effect(self, x, c_source, c_target):
        """估计因果效应"""
        # 生成反事实
        x_cf, _ = self.generate_counterfactuals(x, c_source, c_target)

        # 生成源条件下的重构
        with torch.no_grad():
            n = torch.zeros(x.size(0), self.pgm_model.n_dim, device=self.device)
            outputs = self.pgm_model(x, None, c_source, None, n)

            if isinstance(outputs, dict) and 'x_source_recon' in outputs:
                x_source_recon = outputs['x_source_recon']
            else:
                x_source_recon = outputs

        # 计算个体处理效应
        ite = x_cf - x_source_recon

        # 计算平均处理效应
        ate = ite.mean(dim=0)

        return ate, ite, x_source_recon, x_cf

    def do_intervention(self, x, c_source, c_target, intervention_mask):
        """执行干预操作"""
        # 创建混合条件
        _, c_intervened = self.do_operator(x, c_source, c_target, intervention_mask)

        # 获取潜在表示
        z = self.get_latent_representations(x, c_source)

        # 应用因果图
        z_intervened = self.causal_graph(z)

        # 解码
        with torch.no_grad():
            c_intervened_adapted = self.pgm_model.CombAdaptor(c_intervened)
            n = torch.zeros(x.size(0), self.pgm_model.n_dim, device=self.device)

            z_c = torch.cat([z_intervened, c_intervened_adapted, n], 1)
            x_intervened = self.pgm_model.decoder(z_c)

        return x_intervened

    def analyze_causal_paths(self, threshold=0.5):
        """分析潜在空间中的因果路径"""
        adj = torch.sigmoid(self.causal_graph.adj_matrix).detach().cpu().numpy()

        # 提取有效边
        edges = []
        for i in range(adj.shape[0]):
            for j in range(adj.shape[1]):
                if adj[i, j] > threshold and i != j:
                    edges.append((i, j, adj[i, j]))

        # 计算节点中心性
        out_degree = adj.sum(axis=1)  # 出度
        in_degree = adj.sum(axis=0)  # 入度
        centrality = out_degree + in_degree  # 总中心性

        return edges, centrality
