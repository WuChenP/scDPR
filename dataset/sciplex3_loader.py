"""
Sci-Plex3 Dataset Loader for Intervention Consistency Experiments

This module provides dataset loading functions for sci-Plex3 data,
specifically for dose-response and counterfactual validation experiments.

The loader filters samples where the same drug appears in at least 3 dose levels.

Author: Cell Perturbation Team
"""

import numpy as np
import scanpy as sc
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Tuple
from scipy import sparse
import matplotlib.pyplot as plt

class Sciplex3InterventionDataset(Dataset):
    """
    Dataset for sci-Plex3 intervention consistency experiments.
    
    Returns:
        - control gene expression
        - perturbed gene expression  
        - drug name (SMILES)
        - dose
        - cell line (cell_type)
    
    Filters samples where the same drug appears in at least min_doses dose levels.
    """
    
    def __init__(
        self,
        adata,
        min_doses: int = 3,
        split: Optional[str] = None,
        split_key: str = "split_random",
        control_col: str = "control",
        transform: Optional[callable] = None
    ):
        """
        Parameters
        ----------
        adata : AnnData
            The full dataset containing control and treated cells.
        min_doses : int
            Minimum number of dose levels for a drug to be included (default: 3).
        split : str, optional
            If provided, filter by split column (e.g., 'train', 'test').
        split_key : str
            Column name for split information in adata.obs.
        control_col : str
            Column name for control indicator in adata.obs.
        transform : callable, optional
            Optional transform to apply to gene expression data.
        """
        self.min_doses = min_doses
        self.transform = transform
        
        # Filter by split if specified
        if split is not None and split_key in adata.obs:
            adata = adata[adata.obs[split_key] == split].copy()
        
        # Find drugs with at least min_doses dose levels
        self.valid_drugs = self._find_drugs_with_multiple_doses(adata, min_doses)
        
        if len(self.valid_drugs) == 0:
            raise ValueError(f"No drugs found with at least {min_doses} dose levels")
        
        print(f"Found {len(self.valid_drugs)} drugs with >= {min_doses} dose levels")
        
        # Filter to only include valid drugs and non-control cells
        drug_mask = adata.obs['SMILES'].isin(self.valid_drugs)
        treated_mask = ~adata.obs[control_col].astype(bool) if control_col in adata.obs else adata.obs['dose'] > 0
        self.adata = adata[drug_mask & treated_mask].copy()
        
        # Get control cells
        if control_col in adata.obs:
            ctrl_mask = adata.obs[control_col].astype(bool)
            self.ctrl_adata = adata[ctrl_mask].copy()
        else:
            self.ctrl_adata = adata[adata.obs['dose'] == 0].copy()
        
        print(f"Dataset: {len(self.adata)} treated cells, {len(self.ctrl_adata)} control cells")
        
        # Build cell type to control index mapping
        self._build_ctrl_index_map()
        
        # Extract relevant data
        self._prepare_data()
    
    def _find_drugs_with_multiple_doses(
        self,
        adata,
        min_doses: int = 3
    ) -> List[str]:
        """
        Find drugs that appear in at least min_doses dose levels.
        
        Parameters
        ----------
        adata : AnnData
        min_doses : int
        
        Returns
        -------
        List of drug SMILES strings that meet the criteria
        """
        if 'dose' not in adata.obs.columns:
            raise ValueError("'dose' column not found in adata.obs")
        
        if 'SMILES' not in adata.obs.columns:
            raise ValueError("'SMILES' column not found in adata.obs")
        
        valid_drugs = []
        for drug in adata.obs['SMILES'].unique():
            mask = adata.obs['SMILES'] == drug
            doses = adata.obs.loc[mask, 'dose'].unique()
            # Exclude dose = 0 (control)
            non_zero_doses = [d for d in doses if d > 0]
            if len(non_zero_doses) >= min_doses:
                valid_drugs.append(drug)
        
        return valid_drugs
    
    def _build_ctrl_index_map(self):
        """Build mapping from cell type to control cell indices."""
        if 'cell_type' not in self.ctrl_adata.obs.columns:
            raise ValueError("'cell_type' column not found in control cells")
        
        ctrl_cell_types = self.ctrl_adata.obs['cell_type'].values
        self._ctrl_by_type: Dict[str, List[int]] = {}
        for i, ct in enumerate(ctrl_cell_types):
            self._ctrl_by_type.setdefault(ct, []).append(i)
        self._ctrl_all = list(range(len(self.ctrl_adata)))
    
    def _prepare_data(self):
        """Prepare gene expression data and metadata."""
        # Convert sparse to dense if needed
        if sparse.issparse(self.adata.X):
            self.data = self.adata.X.toarray()
        else:
            self.data = self.adata.X
        
        if sparse.issparse(self.ctrl_adata.X):
            self.ctrl_data = self.ctrl_adata.X.toarray()
        else:
            self.ctrl_data = self.ctrl_adata.X
        
        # Extract metadata
        self.drug_names = self.adata.obs['SMILES'].values.tolist()
        self.doses = self.adata.obs['dose'].values.tolist()
        self.cell_types = self.adata.obs['cell_type'].values.tolist()
        
        # Get unique drug-dose combinations for each sample
        self.drug_dose_combinations = list(zip(self.drug_names, self.doses))
    
    def __len__(self) -> int:
        return len(self.adata)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Get a single sample.
        
        Returns
        -------
        dict with keys:
            - control_expr: torch.Tensor (gene_dim,)
            - perturbed_expr: torch.Tensor (gene_dim,)
            - drug_name: str
            - dose: float
            - cell_type: str
            - drug_dose_idx: int (index into encoded drug-dose)
        """
        # Get perturbed expression
        perturbed_expr = torch.tensor(self.data[idx], dtype=torch.float32)
        
        # Get corresponding control (by cell type)
        cell_type = self.cell_types[idx]
        ctrl_pool = self._ctrl_by_type.get(cell_type, self._ctrl_all)
        ctrl_idx = ctrl_pool[np.random.randint(len(ctrl_pool))]
        control_expr = torch.tensor(self.ctrl_data[ctrl_idx], dtype=torch.float32)
        
        # Apply transform if specified
        if self.transform is not None:
            control_expr = self.transform(control_expr)
            perturbed_expr = self.transform(perturbed_expr)
        
        return {
            'control_expr': control_expr,
            'perturbed_expr': perturbed_expr,
            'drug_name': self.drug_names[idx],
            'dose': self.doses[idx],
            'cell_type': cell_type,
        }
    
    def get_drug_dose_levels(self, drug: str) -> List[float]:
        """Get all dose levels for a specific drug."""
        mask = np.array(self.drug_names) == drug
        doses = np.array(self.doses)[mask]
        return sorted(list(set(doses)))
    
    def get_samples_by_drug(
        self,
        drug: str,
        cell_type: Optional[str] = None
    ) -> List[int]:
        """Get indices of samples for a specific drug (optionally filtered by cell type)."""
        mask = np.array(self.drug_names) == drug
        if cell_type is not None:
            mask &= np.array(self.cell_types) == cell_type
        return list(np.where(mask)[0])
    
    def get_control_by_celltype(self, cell_type: str) -> np.ndarray:
        """Get control expression for a specific cell type."""
        if cell_type in self._ctrl_by_type:
            indices = self._ctrl_by_type[cell_type]
            return self.ctrl_data[indices].mean(axis=0)
        return self.ctrl_data.mean(axis=0)


def create_dose_response_dataset(
    adata,
    drug: str,
    cell_type: str,
    control_col: str = "control",
    min_samples_per_dose: int = 5
) -> Tuple[np.ndarray, np.ndarray, List[float], List[int]]:
    """
    Create dose-response dataset for a specific drug-cell type combination.
    
    Parameters
    ----------
    adata : AnnData
    drug : str
        Drug SMILES identifier
    cell_type : str
        Cell type name
    control_col : str
        Control column name
    min_samples_per_dose : int
        Minimum samples required per dose level
        
    Returns
    -------
    Tuple of:
        - control_exprs: array of control expressions per dose
        - perturbed_exprs: array of perturbed expressions per dose
        - doses: list of dose levels
        - sample_counts: number of samples per dose
    """
    # Filter for treated cells
    mask = (adata.obs['SMILES'] == drug) & \
           (adata.obs['cell_type'] == cell_type) & \
           (adata.obs['dose'] > 0)
    treated_adata = adata[mask]
    
    # Get control cells
    if control_col in adata.obs:
        ctrl_mask = adata.obs[control_col].astype(bool) & (adata.obs['cell_type'] == cell_type)
    else:
        ctrl_mask = (adata.obs['dose'] == 0) & (adata.obs['cell_type'] == cell_type)
    ctrl_adata = adata[ctrl_mask]
    
    if len(treated_adata) == 0 or len(ctrl_adata) == 0:
        return None, None, None, None
    
    # Get unique doses
    doses = sorted(treated_adata.obs['dose'].unique())
    
    control_exprs = []
    perturbed_exprs = []
    valid_doses = []
    sample_counts = []
    
    for dose in doses:
        dose_mask = treated_adata.obs['dose'] == dose
        dose_indices = treated_adata.obs[dose_mask].index.tolist()
        
        if len(dose_indices) < min_samples_per_dose:
            continue
        
        # Get perturbed expressions
        if sparse.issparse(treated_adata.X):
            pert_x = treated_adata[dose_indices].X.toarray()
        else:
            pert_x = treated_adata[dose_indices].X
        perturbed_exprs.append(pert_x.mean(axis=0))
        
        # Get mean control expression
        if sparse.issparse(ctrl_adata.X):
            ctrl_x = ctrl_adata.X.toarray()
        else:
            ctrl_x = ctrl_adata.X
        control_exprs.append(ctrl_x.mean(axis=0))
        
        valid_doses.append(dose)
        sample_counts.append(len(dose_indices))
    
    if len(valid_doses) < 2:
        return None, None, None, None
    
    return (
        np.array(control_exprs),
        np.array(perturbed_exprs),
        valid_doses,
        sample_counts
    )


def filter_drugs_by_dose_count(
    adata,
    min_doses: int = 3,
    dose_col: str = "dose",
    drug_col: str = "SMILES"
) -> Dict[str, List[float]]:
    """
    Filter drugs by number of dose levels.
    
    Parameters
    ----------
    adata : AnnData
    min_doses : int
        Minimum number of dose levels required
    dose_col : str
        Column name for dose
    drug_col : str
        Column name for drug identifier
        
    Returns
    -------
    Dict mapping drug -> list of dose levels
    """
    drug_doses = {}
    
    for drug in adata.obs[drug_col].unique():
        mask = adata.obs[drug_col] == drug
        doses = adata.obs.loc[mask, dose_col].unique()
        non_zero_doses = sorted([d for d in doses if d > 0])
        
        if len(non_zero_doses) >= min_doses:
            drug_doses[drug] = non_zero_doses
    
    return drug_doses


def get_dose_response_data_loader(
    adata,
    drug: str,
    cell_type: str,
    batch_size: int = 32,
    shuffle: bool = False,
    control_col: str = "control"
) -> Dataset:
    """
    Create a DataLoader for dose-response experiments.
    
    Parameters
    ----------
    adata : AnnData
    drug : str
        Drug SMILES identifier
    cell_type : str
        Cell type name
    batch_size : int
    shuffle : bool
    control_col : str
        
    Returns
    -------
    DataLoader for the specified drug-cell type combination
    """
    # Filter data
    mask = (adata.obs['SMILES'] == drug) & \
           (adata.obs['cell_type'] == cell_type) & \
           (adata.obs['dose'] > 0)
    
    filtered_adata = adata[mask].copy()
    
    # Get control cells
    ctrl_mask = adata.obs[control_col].astype(bool) & (adata.obs['cell_type'] == cell_type)
    ctrl_adata = adata[ctrl_mask].copy()
    
    # Create a simple dataset class
    class DoseResponseSubset(Dataset):
        def __init__(self, treated_adata, ctrl_adata):
            if sparse.issparse(treated_adata.X):
                self.data = treated_adata.X.toarray()
            else:
                self.data = treated_adata.X
            
            if sparse.issparse(ctrl_adata.X):
                self.ctrl_data = ctrl_adata.X.toarray()
            else:
                self.ctrl_data = ctrl_adata.X
            
            self.doses = treated_adata.obs['dose'].values.tolist()
            
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, idx):
            # Random control
            ctrl_idx = np.random.randint(len(self.ctrl_data))
            return {
                'control_expr': torch.tensor(self.ctrl_data[ctrl_idx], dtype=torch.float32),
                'perturbed_expr': torch.tensor(self.data[idx], dtype=torch.float32),
                'dose': self.doses[idx]
            }
    
    dataset = DoseResponseSubset(filtered_adata, ctrl_adata)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


# ============================================================================
# Plotting Functions
# ============================================================================

def plot_dose_response(
    drug_name: str,
    doses: List[float],
    true_logFC: np.ndarray,
    predicted_logFC: np.ndarray,
    baseline_logFC: Optional[np.ndarray] = None,
    output_path: Optional[str] = None,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
    gene_names: Optional[List[str]] = None,
    top_n_genes: int = 10
) -> 'plt.Figure':
    """
    Plot dose-response curves comparing ground truth, scDPR predictions, and baseline.
    
    Parameters
    ----------
    drug_name : str
        Name/SMILES of the drug
    doses : List[float]
        List of dose levels
    true_logFC : np.ndarray
        Ground truth log fold change (n_doses, n_genes) or (n_doses,)
    predicted_logFC : np.ndarray
        scDPR predicted log fold change (n_doses, n_genes) or (n_doses,)
    baseline_logFC : np.ndarray, optional
        Baseline model log fold change (n_doses, n_genes) or (n_doses,)
    output_path : str, optional
        Path to save the figure
    title : str, optional
        Plot title (defaults to drug_name)
    figsize : Tuple[int, int]
        Figure size
    gene_names : List[str], optional
        List of gene names for multi-gene plot
    top_n_genes : int
        Number of top variable genes to plot (if gene_names provided)
        
    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    
    # Compute mean logFC across genes if 2D array
    if len(true_logFC.shape) > 1:
        true_mean = true_logFC.mean(axis=1)
        pred_mean = predicted_logFC.mean(axis=1)
        baseline_mean = baseline_logFC.mean(axis=1) if baseline_logFC is not None else None
        
        # If gene names provided, select top variable genes
        if gene_names is not None and len(gene_names) == true_logFC.shape[1]:
            gene_var = np.var(true_logFC, axis=0)
            top_genes_idx = np.argsort(gene_var)[-top_n_genes:][::-1]
            
            fig, axes = plt.subplots(2, (top_n_genes + 1) // 2, figsize=figsize)
            axes = axes.flatten()
            
            for i, gene_idx in enumerate(top_genes_idx):
                ax = axes[i]
                gene = gene_names[gene_idx]
                
                true_vals = true_logFC[:, gene_idx]
                pred_vals = predicted_logFC[:, gene_idx]
                
                ax.plot(doses, true_vals, 'b-o', label='Ground Truth', linewidth=2, markersize=6)
                ax.plot(doses, pred_vals, 'r--s', label='scDPR', linewidth=2, markersize=6)
                
                if baseline_logFC is not None:
                    base_vals = baseline_logFC[:, gene_idx]
                    ax.plot(doses, base_vals, 'g:^', label='Baseline', linewidth=2, markersize=6)
                
                ax.set_xlabel('Dose', fontsize=10)
                ax.set_ylabel('LogFC', fontsize=10)
                ax.set_title(gene, fontsize=10)
                ax.legend(fontsize=8, loc='best')
                ax.grid(True, alpha=0.3)
            
            # Hide unused subplots
            for i in range(len(top_genes_idx), len(axes)):
                axes[i].set_visible(False)
            
            fig.suptitle(title or f'Dose-Response: {drug_name[:30]}...', fontsize=14)
            plt.tight_layout()
            
    else:
        # Single curve plot
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.plot(doses, true_logFC, 'b-o', label='Ground Truth', linewidth=2, markersize=8)
        ax.plot(doses, predicted_logFC, 'r--s', label='scDPR', linewidth=2, markersize=8)
        
        if baseline_logFC is not None:
            ax.plot(doses, baseline_logFC, 'g:^', label='Baseline', linewidth=2, markersize=8)
        
        ax.set_xlabel('Dose', fontsize=12)
        ax.set_ylabel('Mean LogFC', fontsize=12)
        ax.set_title(title or f'Dose-Response: {drug_name[:30]}...', fontsize=14)
        ax.legend(fontsize=10, loc='best')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
    
    if output_path:
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved dose-response plot to {output_path}")
    
    return fig


def plot_dose_response_metrics(
    metrics: Dict[str, float],
    output_path: Optional[str] = None,
    title: str = "Dose-Response Metrics"
) -> plt.Figure:
    """
    Plot bar chart comparing dose-response metrics.
    
    Parameters
    ----------
    metrics : Dict[str, float]
        Dictionary of metric names and values (e.g., {'PCC': 0.8, 'MSE': 0.1})
    output_path : str, optional
        Path to save the figure
    title : str
        Plot title
        
    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metric_names = list(metrics.keys())
    values = list(metrics.values())
    
    bars = ax.bar(metric_names, values, color=['steelblue', 'coral', 'forestgreen', 'gold'])
    
    ax.set_xlabel('Metric', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.4f}',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords="offset points",
                   ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    if output_path:
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved metrics plot to {output_path}")
    
    return fig


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Test sci-Plex3 dataset loader")
    # parser.add_argument("--data_path", type=str, required=True, help="Path to h5ad file")
    parser.add_argument("--data_path", type=str,
                        default="../data/sciplex_2.h5ad",
                        help="Path to h5ad file")
    parser.add_argument("--min_doses", type=int, default=3, help="Minimum dose levels")
    args = parser.parse_args()
    
    # Load data
    print(f"Loading data from {args.data_path}")
    adata = sc.read_h5ad(args.data_path)
    print(f"Loaded {adata.n_obs} cells, {adata.n_vars} genes")
    
    # Create dataset
    dataset = Sciplex3InterventionDataset(adata, min_doses=args.min_doses)
    print(f"Created dataset with {len(dataset)} samples")
    
    # Print available drugs
    print(f"\nAvailable drugs with >= {args.min_doses} doses:")
    for drug in dataset.valid_drugs[:5]:
        doses = dataset.get_drug_dose_levels(drug)
        print(f"  {drug[:30]}... : {doses}")
