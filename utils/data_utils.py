import numpy as np
import torch
import anndata as ad
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class CellPerturbDataset(Dataset):
    def __init__(self, adata):
        """
        初始化单细胞扰动数据集

        参数:
            adata: AnnData对象
        """
        self.adata = adata

        # 预处理细胞类型
        if "cell_type" not in adata.obs.columns:
            raise ValueError("adata.obs must contain 'cell_type' column")
        self.cell_type_encoder = LabelEncoder()
        self.cell_types = self.cell_type_encoder.fit_transform(adata.obs["cell_type"])

        # 检查必要列
        for col in ["smiles", "dose"]:
            if col not in adata.obs.columns:
                raise ValueError(f"adata.obs must contain '{col}' column")

        # 记录基因维度
        self.gene_dim = adata.n_vars

        # 标准化表达数据
        self.scaler = StandardScaler()
        self.expr = self.scaler.fit_transform(adata.X.toarray() if adata.isbacked else adata.X)

    def __len__(self):
        return self.adata.n_obs

    def __getitem__(self, idx):
        return {
            'smiles': self.adata.obs["smiles"].iloc[idx],
            'dose': self.adata.obs["dose"].iloc[idx],
            'expr': self.expr[idx].astype(np.float32),
            'cell_type': self.cell_types[idx],
            'perturbed_expr': self.expr[idx].astype(np.float32)
        }


def create_dataloaders(adata, batch_size=32, split_ratio=0.8, shuffle=True):
    """
    创建训练和测试数据加载器

    返回:
        train_loader, test_loader, cell_type_encoder
    """
    # 创建完整数据集
    full_dataset = CellPerturbDataset(adata)

    # 创建索引分割
    indices = np.arange(len(full_dataset))
    train_idx, test_idx = train_test_split(
        indices,
        train_size=split_ratio,
        shuffle=shuffle,
        random_state=42
    )

    # 创建子数据集
    train_dataset = torch.utils.data.Subset(full_dataset, train_idx)
    test_dataset = torch.utils.data.Subset(full_dataset, test_idx)

    # 自定义批处理函数
    def custom_collate_fn(batch):
        return {
            'smiles': [item['smiles'] for item in batch],
            'dose': torch.tensor([item['dose'] for item in batch], dtype=torch.float),
            'expr': torch.stack([torch.tensor(item['expr']) for item in batch]),
            'cell_type': torch.tensor([item['cell_type'] for item in batch], dtype=torch.long),
            'perturbed_expr': torch.stack([torch.tensor(item['perturbed_expr']) for item in batch])
        }

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=custom_collate_fn
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=custom_collate_fn
    )

    return train_loader, test_loader, full_dataset.cell_type_encoder