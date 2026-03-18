import csv
import json
import os
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from model_scDPR import LatentCausalModel


class LatentCausalTrainer:

    def __init__(
        self,
        model: LatentCausalModel,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: Optional[torch.device] = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        total_epochs: int = 50,
        warmup_epochs: int = 5,
        lambda_kl: float = 1.0,
        lambda_ot: float = 0.1,
        lambda_dag: float = 0.1,
        lambda_cf: float = 1.0,
        reconstruction_loss: str = "gaussian",
        grad_clip: Optional[float] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.lambda_kl = lambda_kl
        self.lambda_ot = lambda_ot
        self.lambda_dag = lambda_dag
        self.lambda_cf = lambda_cf
        self.grad_clip = grad_clip

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", patience=5, factor=0.5, min_lr=1e-6
        )

        self.recon_mode = reconstruction_loss.lower()
        if self.recon_mode not in {"gaussian", "mse"}:
            raise ValueError("reconstruction_loss  'gaussian'  'mse'")
        self.gaussian_nll = nn.GaussianNLLLoss()
        self.best_val = float("inf")
        self.best_state = None

    def train(self, save_dir: str, early_stop_patience: int = 10):
        os.makedirs(save_dir, exist_ok=True)
        history = []

        es_best_loss = float("inf")
        es_counter = 0

        for epoch in range(self.total_epochs):
            train_metrics = self._run_epoch(epoch, training=True)
            train_metrics["epoch"] = epoch
            history.append(train_metrics)
            print(
                f"[Train][Epoch {epoch + 1}/{self.total_epochs}] "
                f"MSE: {train_metrics['mse']:.4f} | "
                f"R2: {train_metrics['r2_mean']:.4f} | "
                f"PCC: {train_metrics['pcc']:.4f}"
            )

            val_metrics = self._run_epoch(epoch, training=False) if self.val_loader else None

            if val_metrics:
                self.scheduler.step(val_metrics["loss_total"])
                val_metrics["epoch"] = epoch
                history.append(val_metrics)
                print(
                    f"[Val][Epoch {epoch + 1}/{self.total_epochs}] "
                    f"MSE: {val_metrics['mse']:.4f} | "
                    f"R2: {val_metrics['r2_mean']:.4f} | "
                    f"PCC: {val_metrics['pcc']:.4f}"
                )

                if not torch.isinf(torch.tensor(val_metrics["loss_total"])) and val_metrics["loss_total"] < self.best_val:
                    self.best_val = val_metrics["loss_total"]
                    self.best_state = {
                        "model": self.model.state_dict(),
                        "optimizer": self.optimizer.state_dict(),
                        "epoch": epoch,
                        "metrics": val_metrics,
                    }
                    torch.save(self.best_state, os.path.join(save_dir, "best_model.pt"))


                if epoch >= self.warmup_epochs:
                    val_loss = val_metrics["loss_total"]
                    if val_loss < es_best_loss:
                        es_best_loss = val_loss
                        es_counter = 0
                    else:
                        es_counter += 1
                        print(
                            f"[EarlyStopping] loss_total 未改善 "
                            f"({es_counter}/{early_stop_patience})，"
                            f"best: {es_best_loss:.6f}"
                        )
                        if es_counter >= early_stop_patience:
                            print(
                                f"[EarlyStopping] val loss_total  {early_stop_patience} ，"
    
                            )
                            break

        with open(os.path.join(save_dir, "training_history.json"), "w") as fp:
            json.dump(history, fp, indent=2)

        if history:
            fieldnames = sorted({key for record in history for key in record.keys()})
            with open(os.path.join(save_dir, "training_history.csv"), "w", newline="", encoding="utf-8") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                for record in history:
                    writer.writerow(record)

        return history

    def _warmup_scale(self, epoch):
        if epoch < self.warmup_epochs:
            return 0.0
        progress = (epoch - self.warmup_epochs + 1) / max(1, self.total_epochs - self.warmup_epochs + 1)
        return min(1.0, progress)

    def _run_epoch(self, epoch: int, training: bool):
        loader = self.train_loader if training else self.val_loader
        if loader is None:
            return {}

        mode = "train" if training else "eval"
        if training:
            self.model.train()
        else:
            self.model.eval()

        metrics = {"loss_total": 0.0, "loss_recon": 0.0, "loss_kl": 0.0, "loss_cf": 0.0, "loss_ot": 0.0, "loss_dag": 0.0}
        extra = {"r2_mean": 0.0, "r2_var": 0.0, "mse": 0.0, "pcc": 0.0, "ot_scale": 0.0}
        n_batches = 0

        ot_scale = self._warmup_scale(epoch)
        dag_weight = self.lambda_dag * ot_scale
        ot_weight = self.lambda_ot * ot_scale

        progress = tqdm(
            loader,
            desc=f"{mode.capitalize()} Epoch {epoch + 1}/{self.total_epochs}",
            leave=False,
            dynamic_ncols=True,
        )

        for batch in progress:
            control, target = batch["features"]
            condition = batch["label"]

            control = control.to(self.device)
            target = target.to(self.device)
            condition = condition.to(self.device)

            outputs = self.model(control, condition, target_x=target)
            losses = self._compute_losses(outputs, target, ot_weight, dag_weight)
            loss_total = losses["loss_total"]

            if training:
                self.optimizer.zero_grad()
                loss_total.backward()
                if self.grad_clip:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            for key in metrics:
                metrics[key] += losses.get(key, 0.0)

            cov_drug = batch.get("cov_drug", None)
            batch_stats = self._compute_batch_metrics(outputs, target, control, cov_drug)
            for key in extra:
                extra[key] += batch_stats.get(key, 0.0)

            n_batches += 1
            progress.set_postfix(
                loss=float(loss_total.detach().item()),
                r2=float(batch_stats["r2_mean"]),
                mse=float(batch_stats["mse"]),
            )

        for key in metrics:
            metrics[key] /= max(1, n_batches)
        for key in extra:
            extra[key] /= max(1, n_batches)

        metrics = {k: float(v) for k, v in metrics.items()}
        extra = {k: float(v) for k, v in extra.items()}

        return {**metrics, **extra, "mode": mode}

    def _compute_losses(self, outputs: Dict[str, torch.Tensor], target: torch.Tensor, lambda_ot: float, lambda_dag: float):
        mean, var = outputs["mean"], outputs["var"]
        cf_mean = outputs["cf_mean"]
        mu, logvar = outputs["mu"], outputs["logvar"]

        if self.recon_mode == "gaussian":
            recon_loss = self.gaussian_nll(mean, target, var)
        else:
            recon_loss = F.mse_loss(mean, target)

        cf_loss = F.mse_loss(cf_mean, target)
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        ot_loss = outputs["wasserstein_distance"] if outputs["wasserstein_distance"] is not None else torch.tensor(
            0.0, device=target.device
        )
        dag_loss = outputs["dag_constraint"] if outputs["dag_constraint"] is not None else torch.tensor(
            0.0, device=target.device
        )

        total_loss = (
            recon_loss
            + self.lambda_kl * kl_loss
            + self.lambda_cf * cf_loss
            + lambda_ot * ot_loss
            + lambda_dag * dag_loss
        )

        return {
            "loss_total": total_loss,
            "loss_recon": recon_loss.detach(),
            "loss_cf": cf_loss.detach(),
            "loss_kl": kl_loss.detach(),
            "loss_ot": (lambda_ot * ot_loss).detach(),
            "loss_dag": (lambda_dag * dag_loss).detach(),
        }

    @torch.no_grad()
    def _compute_batch_metrics(self, outputs, target, control, cov_drug=None):
        pred = outputs["mean"].cpu().numpy()
        target_np = target.cpu().numpy()
        control_np = control.cpu().numpy()

        yp_m = pred.mean(axis=0)
        yp_v = pred.var(axis=0)
        yt_m = target_np.mean(axis=0)
        yt_v = target_np.var(axis=0)

        r2_mean = r2_score(yt_m, yp_m)
        r2_var = r2_score(yt_v, yp_v)
        mse_val = mean_squared_error(target_np, pred)

        return {"r2_mean": r2_mean, "r2_var": r2_var, "mse": mse_val}

    @torch.no_grad()
    def export_counterfactuals(self, loader: DataLoader, save_path: str):
        self.model.eval()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        cf_list, meta = [], []
        for batch in loader:
            control, target = batch["features"]
            condition = batch["label"]
            cf = self.model.generate_counterfactual(control.to(self.device), condition.to(self.device))
            cf_list.append(cf.cpu().numpy())
            meta.extend(batch["cov_drug"])

        np.savez_compressed(save_path, counterfactual=np.concatenate(cf_list, axis=0), drug=meta)

