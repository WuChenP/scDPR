
import argparse
import importlib.util
import json
import os
from pathlib import Path
import rdkit.rdBase

import numpy as np
import scanpy as sc
import torch
from torch.utils.data import DataLoader

from Trainer._utils import train_valid_test
from dataset.H5ADDataset import DrugDoseAnnDataset
from model_scDPR import LatentCausalModel


def load_trainer_class():
    trainer_path = Path(__file__).resolve().parent / "Trainer_scDPR.py"
    spec = importlib.util.spec_from_file_location("causal_trainer_module", trainer_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LatentCausalTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train latent causal model with OT regularization")
    parser.add_argument("--data_path", type=str, default="./data/sciplex.h5ad")
    parser.add_argument("--output_dir", type=str, default="./checkpoint")
    parser.add_argument("--split_key", type=str, default="split_random")
    parser.add_argument("--obs_key", type=str, default="cov_drug")
    parser.add_argument("--comb_num", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-8)
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--cond_latent_dim", type=int, default=64)
    parser.add_argument("--noise_dim", type=int, default=10)
    parser.add_argument("--encoder_hidden", nargs="+", type=int, default=[256, 128])
    parser.add_argument("--decoder_hidden", nargs="+", type=int, default=[128, 256])
    parser.add_argument("--adaptor_hidden", nargs="+", type=int, default=[128])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lambda_kl", type=float, default=1.0)
    parser.add_argument("--lambda_ot", type=float, default=0.1)
    parser.add_argument("--lambda_dag", type=float, default=0.1)
    parser.add_argument("--ot_eps", type=float, default=10.0, help="OT Sinkhorn epsilon parameter")
    parser.add_argument("--lambda_cf", type=float, default=1.0)
    parser.add_argument("--recon_loss", type=str, default="gaussian", choices=["gaussian", "mse"])
    parser.add_argument("--grad_clip", type=float, default=None)
    parser.add_argument("--export_counterfactuals", action="store_true")
    return parser.parse_args()


def build_dataloader(adata, args, dtype):
    if adata is None:
        return None
    dataset = DrugDoseAnnDataset(adata, dtype=dtype, obs_key=args.obs_key, comb_num=args.comb_num)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(dtype == "train"),
        drop_last=(dtype == "train"),
    )
    return dataset, loader


def main():
    args = parse_args()
    set_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "config.json"), "w", encoding="utf-8") as fp:
        json.dump(vars(args), fp, indent=2, ensure_ascii=False)

    print(f"{args.data_path}")
    adata = sc.read_h5ad(args.data_path)

    if args.split_key in adata.obs.columns:
        unique_values = adata.obs[args.split_key].unique().tolist()
        print(f"{args.split_key} : {unique_values}")


        adata.obs[args.split_key] = adata.obs[args.split_key].str.lower()
        print(f" {adata.obs[args.split_key].unique().tolist()}")

    ensure_split_column(adata, args.split_key)

    train_data, val_data, _ = train_valid_test(adata, split_key=args.split_key)
    train_dataset, train_loader = build_dataloader(train_data, args, "train")
    val_dataset, val_loader = build_dataloader(val_data, args, "test")

    gene_dim = adata.X.shape[1]
    condition_dim = train_dataset.encode_drug_doses.shape[1]

    model = LatentCausalModel(
        gene_dim=gene_dim,
        condition_dim=condition_dim,
        latent_dim=args.latent_dim,
        cond_latent_dim=args.cond_latent_dim,
        noise_dim=args.noise_dim,
        encoder_hidden=args.encoder_hidden,
        decoder_hidden=args.decoder_hidden,
        adaptor_hidden=args.adaptor_hidden,
        dropout=args.dropout,
        ot_eps=args.ot_eps,
    )

    trainer_cls = load_trainer_class()
    trainer = trainer_cls(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=args.lr,
        weight_decay=args.weight_decay,
        total_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        lambda_kl=args.lambda_kl,
        lambda_ot=args.lambda_ot,
        lambda_dag=args.lambda_dag,
        lambda_cf=args.lambda_cf,
        reconstruction_loss=args.recon_loss,
        grad_clip=args.grad_clip,
    )

    save_dir = args.output_dir
    history = trainer.train(save_dir=save_dir)
    print(, trainer.best_val)


if __name__ == "__main__":
    main()
