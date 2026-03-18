from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.causal_components import CausalGraphLearner, DoOperator
from utils.ot_utils import OptimalTransport


class FeedForward(nn.Module):
    """通用前馈网络构件，便于在编码器/解码器/适配器中复用。"""

    def __init__(self, sizes, dropout):
        super().__init__()
        layers = []
        for idx, (in_dim, out_dim) in enumerate(zip(sizes[:-1], sizes[1:])):
            layers.append(nn.Linear(in_dim, out_dim))
            if idx < len(sizes) - 2:
                layers.append(nn.BatchNorm1d(out_dim))
                layers.append(nn.LeakyReLU(0.2))
                layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers) if layers else nn.Identity()

    def forward(self, x):
        return self.net(x)


class Encoder(nn.Module):
    """同时输出均值与对数方差的编码器。"""

    def __init__(self, input_dim, hidden_dims, latent_dim, dropout):
        super().__init__()
        dims = [input_dim] + hidden_dims
        self.backbone = FeedForward(dims, dropout)
        last_dim = hidden_dims[-1] if hidden_dims else input_dim
        self.mu = nn.Linear(last_dim, latent_dim)
        self.logvar = nn.Linear(last_dim, latent_dim)

    def forward(self, x):
        h = self.backbone(x)
        mu = self.mu(h)
        logvar = self.logvar(h)
        return mu, logvar


class Decoder(nn.Module):
    """输出 mean+log-variance 的重构头。"""

    def __init__(self, input_dim, hidden_dims, gene_dim, dropout):
        super().__init__()
        dims = [input_dim] + hidden_dims
        self.backbone = FeedForward(dims, dropout)
        last_dim = hidden_dims[-1] if hidden_dims else input_dim
        self.out = nn.Linear(last_dim, gene_dim * 2)

    def forward(self, z):
        h = self.backbone(z)
        recon = self.out(h)
        mean, logvar = torch.chunk(recon, 2, dim=1)
        var = F.softplus(logvar) + 1e-4
        return mean, var


class ConditionAdaptor(nn.Module):
    """将药物/剂量指纹压缩到条件潜在空间，包含GRU层处理序列特征。"""

    def __init__(self, input_dim, hidden_dims, cond_dim, dropout):
        super().__init__()
        self.has_gru = len(hidden_dims) > 0
        
        if self.has_gru:
            gru_hidden = hidden_dims[0]
            self.gru = nn.GRU(
                input_size=input_dim,
                hidden_size=gru_hidden,
                batch_first=True,
                bias=False
            )
            gru_output_dim = gru_hidden
        else:
            self.gru = None
            gru_output_dim = input_dim
        
        dims = [gru_output_dim] + hidden_dims[1:] + [cond_dim] if self.has_gru else [input_dim] + hidden_dims + [cond_dim]
        self.backbone = FeedForward(dims, dropout)

    def forward(self, cond):
        if self.has_gru:
            cond_gru = cond.unsqueeze(1)
            _, h_n = self.gru(cond_gru)
            cond = h_n.squeeze(0)
        return self.backbone(cond)


class LatentCausalHead(nn.Module):
    """潜在空间因果模块：学习DAG并与目标潜在对齐。"""

    def __init__(self, latent_dim, hidden_dim=64, ot_eps=0.1, ot_max_iter=100):
        super().__init__()
        self.graph = CausalGraphLearner(latent_dim, hidden_dim)
        self.ot = OptimalTransport(eps=ot_eps, max_iter=ot_max_iter)
        self.do_op = DoOperator()

    def forward(self, z_source, z_target=None):
        outputs = {}
        z_causal = self.graph(z_source)
        outputs["z_causal"] = z_causal
        outputs["dag_constraint"] = self.graph.get_dag_constraint_loss(lambda_dag=1.0)

        if z_target is not None:
            P, W = self.ot(z_causal, z_target)
            outputs["ot_plan"] = P
            outputs["wasserstein_distance"] = W
        else:
            outputs["ot_plan"] = None
            outputs["wasserstein_distance"] = None

        return outputs

    def intervene(self, x, cond_src, cond_tgt, mask):
        _, cond_new = self.do_op(x, cond_src, cond_tgt, mask)
        return cond_new


class LatentCausalModel(nn.Module):
    """融合PGM与潜在因果图的主模型。"""

    def __init__(
        self,
        gene_dim: int,
        condition_dim: int,
        latent_dim: int = 64,
        cond_latent_dim: int = 64,
        noise_dim: int = 10,
        encoder_hidden=(256, 128),
        decoder_hidden=(128, 256),
        adaptor_hidden=(256,),
        dropout: float = 0.1,
        causal_hidden: int = 64,
        ot_eps: float = 10.0,
        ot_max_iter: int = 100,
    ):
        super().__init__()
        self.gene_dim = gene_dim
        self.condition_dim = condition_dim
        self.latent_dim = latent_dim
        self.cond_latent_dim = cond_latent_dim
        self.noise_dim = noise_dim

        self.adaptor = ConditionAdaptor(condition_dim, list(adaptor_hidden), cond_latent_dim, dropout)
        self.encoder = Encoder(gene_dim + cond_latent_dim, list(encoder_hidden), latent_dim, dropout)
        self.decoder = Decoder(latent_dim + cond_latent_dim + noise_dim, list(decoder_hidden), gene_dim, dropout)
        self.causal_head = LatentCausalHead(latent_dim, causal_hidden, ot_eps, ot_max_iter)

    def reparameterize(self, mu, logvar, deterministic: bool = False):
        if deterministic:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def sample_noise(self, batch_size, device):
        return torch.randn(batch_size, self.noise_dim, device=device)

    def encode(self, x, cond_embed):
        mu, logvar = self.encoder(torch.cat([x, cond_embed], dim=1))
        z = self.reparameterize(mu, logvar)
        return mu, logvar, z

    def decode(self, z, cond_embed, noise):
        mean, var = self.decoder(torch.cat([z, cond_embed, noise], dim=1))
        return mean, var

    def forward(
        self,
        control_x: torch.Tensor,
        condition: torch.Tensor,
        target_x: Optional[torch.Tensor] = None,
        target_condition: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        intervention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        batch_size = control_x.size(0)
        device = control_x.device

        if noise is None:
            noise = self.sample_noise(batch_size, device)

        cond_embed = self.adaptor(condition)
        mu, logvar, z = self.encode(control_x, cond_embed)

        z_target = None
        if target_x is not None:
            target_cond = target_condition if target_condition is not None else condition
            target_embed = self.adaptor(target_cond)
            target_mu, target_logvar, z_target = self.encode(target_x, target_embed)
        else:
            target_mu = target_logvar = None

        causal_outputs = self.causal_head(z, z_target)
        z_causal = causal_outputs["z_causal"]

        # 如提供 mask，可在条件空间执行干预
        if intervention_mask is not None and target_condition is not None:
            mixed_condition = self.causal_head.intervene(control_x, condition, target_condition, intervention_mask)
            cond_embed = self.adaptor(mixed_condition)

        mean, var = self.decode(z, cond_embed, noise)
        cf_mean, cf_var = self.decode(z_causal, cond_embed, noise)

        return {
            "mean": mean,
            "var": var,
            "cf_mean": cf_mean,
            "cf_var": cf_var,
            "mu": mu,
            "logvar": logvar,
            "z": z,
            "z_causal": z_causal,
            "z_target": z_target,
            "target_mu": target_mu,
            "target_logvar": target_logvar,
            "wasserstein_distance": causal_outputs.get("wasserstein_distance"),
            "dag_constraint": causal_outputs.get("dag_constraint"),
        }

    def generate_counterfactual(self, control_x, condition, noise=None):
        with torch.no_grad():
            outputs = self.forward(control_x, condition, noise=noise)
        return outputs["cf_mean"]

