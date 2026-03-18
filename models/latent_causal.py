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

        self.pgm_model = pgm_model
        self.pgm_model.eval() 
        self.device = device

        if z_dim is None:
            self.z_dim = pgm_model.z_dim
        else:
            self.z_dim = z_dim

        self.causal_graph = CausalGraphLearner(self.z_dim, hidden_dim=32)
        self.causal_graph.to(device)
        self.ot = OptimalTransport(eps=0.1, max_iter=100)
        self.do_operator = DoOperator()

        self.optimizer = optim.Adam(self.causal_graph.parameters(), lr=0.001)

    def get_latent_representations(self, x, c):

        n = torch.zeros(x.size(0), self.pgm_model.n_dim, device=self.device)
        with torch.no_grad():
            latent = self.pgm_model.get_latent(x, c, n)

            if isinstance(latent, dict) and 'mu' in latent:
                latent = latent['mu']
        return latent

    def train_causal_graph(self, x_source, x_target, c_source, c_target, epochs=100, lambda_dag=0.1):


        z_source = self.get_latent_representations(x_source, c_source)
        z_target = self.get_latent_representations(x_target, c_target)

        losses = []
        for epoch in range(epochs):
            self.optimizer.zero_grad()


            z_transformed = self.causal_graph(z_source)


            P, W = self.ot(z_transformed, z_target)


            dag_loss = self.causal_graph.get_dag_constraint_loss(lambda_dag)


            loss = W + dag_loss

            loss.backward()
            self.optimizer.step()

            losses.append(loss.item())

            if (epoch + 1) % 10 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs}, Loss: {loss.item():.4f}, W: {W.item():.4f}, DAG: {dag_loss.item():.4f}")

        return losses

    def generate_counterfactuals(self, x, c_source, c_target):

        z = self.get_latent_representations(x, c_source)


        z_cf = self.causal_graph(z)


        with torch.no_grad():
            c_target_adapted = self.pgm_model.CombAdaptor(c_target)
            n = torch.zeros(x.size(0), self.pgm_model.n_dim, device=self.device)

            z_c = torch.cat([z_cf, c_target_adapted, n], 1)
            x_cf = self.pgm_model.decoder(z_c)

        return x_cf, z_cf

    def estimate_causal_effect(self, x, c_source, c_target):

        x_cf, _ = self.generate_counterfactuals(x, c_source, c_target)

        with torch.no_grad():
            n = torch.zeros(x.size(0), self.pgm_model.n_dim, device=self.device)
            outputs = self.pgm_model(x, None, c_source, None, n)

            if isinstance(outputs, dict) and 'x_source_recon' in outputs:
                x_source_recon = outputs['x_source_recon']
            else:
                x_source_recon = outputs


        ite = x_cf - x_source_recon

        ate = ite.mean(dim=0)

        return ate, ite, x_source_recon, x_cf

    def do_intervention(self, x, c_source, c_target, intervention_mask):

        _, c_intervened = self.do_operator(x, c_source, c_target, intervention_mask)

        z = self.get_latent_representations(x, c_source)

        z_intervened = self.causal_graph(z)

        with torch.no_grad():
            c_intervened_adapted = self.pgm_model.CombAdaptor(c_intervened)
            n = torch.zeros(x.size(0), self.pgm_model.n_dim, device=self.device)

            z_c = torch.cat([z_intervened, c_intervened_adapted, n], 1)
            x_intervened = self.pgm_model.decoder(z_c)

        return x_intervened

    def analyze_causal_paths(self, threshold=0.5):

        adj = torch.sigmoid(self.causal_graph.adj_matrix).detach().cpu().numpy()

        edges = []
        for i in range(adj.shape[0]):
            for j in range(adj.shape[1]):
                if adj[i, j] > threshold and i != j:
                    edges.append((i, j, adj[i, j]))

        out_degree = adj.sum(axis=1)
        in_degree = adj.sum(axis=0)
        centrality = out_degree + in_degree

        return edges, centrality
