
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy import sparse

from dataset._utils import Drug_dose_encoder
from Trainer._utils import shuffle_adata


def ensure_split_column(adata, split_key, control_col="control"):
    """
    若 split_key 列不存在，则按 control 列区分对照/处理细胞，
    对处理细胞随机做 8:2 train/test 划分，对照细胞标记为 'control'。
    """
    if split_key in adata.obs.columns:
        return
    rng = np.random.RandomState(42)
    split = np.full(adata.n_obs, "control", dtype=object)
    treated_mask = ~adata.obs[control_col].astype(bool).values
    treated_idx = np.where(treated_mask)[0]
    r = rng.rand(len(treated_idx))
    split[treated_idx] = np.where(r < 0.8, "train", "test")
    adata.obs[split_key] = split
    print(f"未找到 {split_key}，已按 '{control_col}' 列随机生成 8:2 训练/验证划分。")


def split_by_control(adata, split_key, control_col="control"):
    """
    根据 control 列将数据集拆分为 train / valid 两个子集，
    两个子集均包含所有对照细胞。

    Parameters
    ----------
    adata : AnnData
    split_key : str
        obs 中存放 'train'/'test' 标签的列名。
    control_col : str
        obs 中标记对照细胞的列名（bool 或 0/1）。

    Returns
    -------
    train_adata, valid_adata : AnnData or None
    """
    shuffled = shuffle_adata(adata)
    ctrl_mask = shuffled.obs[control_col].astype(bool)

    train_idx = shuffled.obs[
        (~ctrl_mask) & (shuffled.obs[split_key] == "train")
    ].index.tolist()
    valid_idx = shuffled.obs[
        (~ctrl_mask) & (shuffled.obs[split_key] == "test")
    ].index.tolist()
    ctrl_idx = shuffled.obs[ctrl_mask].index.tolist()

    train_adata = shuffled[train_idx + ctrl_idx, :] if train_idx else None
    valid_adata = shuffled[valid_idx + ctrl_idx, :] if valid_idx else None
    return train_adata, valid_adata


class ControlColAnnDataset(Dataset):
    """
    基于 control 列的药物扰动数据集。

    与 DrugDoseAnnDataset 的区别：
    - 使用 obs[control_col]（bool/0-1）区分对照细胞与处理细胞，
      而非依赖 dose == 0.0。
    - __getitem__ 按细胞类型从对照细胞池随机抽样，
      而非查找 paired_control_index。

    Parameters
    ----------
    adata : AnnData
        已包含对照细胞与处理细胞的子集（由 split_by_control 生成）。
    dtype : str
        'train' 或 'test'，仅用于日志打印。
    obs_key : str
        存放药物/剂量组合标签的 obs 列名（默认 'cov_drug'）。
    comb_num : int
        组合药物数量，影响 Drug_dose_encoder 的输出维度。
    control_col : str
        标记对照细胞的 obs 列名（默认 'control'）。
    """

    def __init__(self, adata, dtype="train", obs_key="cov_drug",
                 comb_num=1, control_col="control"):
        self.dtype = dtype
        self.obs_key = obs_key

        if sparse.issparse(adata.X):
            import anndata as ad
            import copy
            # uns 可能是普通 dict，使用 copy.deepcopy 而非 .copy(deep=True)
            dense_adata = ad.AnnData(
                X=adata.X.toarray(),
                obs=adata.obs.copy(deep=True),
                var=adata.var.copy(deep=True),
                uns=copy.deepcopy(adata.uns),
            )
        else:
            dense_adata = adata

        ctrl_mask = dense_adata.obs[control_col].astype(bool).values
        self.ctrl_adata = dense_adata[ctrl_mask]
        self.drug_adata = dense_adata[~ctrl_mask]

        print(f"[{dtype}] treated={len(self.drug_adata)}, control={len(self.ctrl_adata)}")

        self.data = torch.tensor(self.drug_adata.X, dtype=torch.float32)
        self.ctrl_data = torch.tensor(self.ctrl_adata.X, dtype=torch.float32)

        # 按细胞类型建立对照索引映射，供同类型随机采样
        ctrl_cell_types = self.ctrl_adata.obs["cell_type"].values
        self._ctrl_by_type: dict[str, list] = {}
        for i, ct in enumerate(ctrl_cell_types):
            self._ctrl_by_type.setdefault(ct, []).append(i)
        self._ctrl_all = list(range(len(self.ctrl_adata)))

        self.drug_type_list = self.drug_adata.obs["SMILES"].to_list()
        self.dose_list = self.drug_adata.obs["dose"].to_list()
        self.obs_list = self.drug_adata.obs[obs_key].to_list()
        self.cell_type_list = self.drug_adata.obs["cell_type"].to_list()

        self.encode_drug_doses = Drug_dose_encoder(
            self.drug_type_list, self.dose_list, comb_num=comb_num
        )
        self.encode_drug_doses = torch.tensor(self.encode_drug_doses, dtype=torch.float32)

    def __len__(self):
        return len(self.drug_adata)

    def __getitem__(self, index):
        cell_type = self.cell_type_list[index]
        ctrl_pool = self._ctrl_by_type.get(cell_type, self._ctrl_all)
        ctrl_idx = ctrl_pool[np.random.randint(len(ctrl_pool))]

        return {
            "features": (self.ctrl_data[ctrl_idx], self.data[index]),
            "label": self.encode_drug_doses[index],
            "cov_drug": self.obs_list[index],
            "cell_type": cell_type,
            "index": index,
        }
