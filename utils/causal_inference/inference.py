import numpy as np
import scanpy as sc
import pandas as pd
import anndata
from scipy.sparse import issparse
from .ot_utils import compute_optimal_transport, compute_barycentric_mapping


class CausalOT:
    """基于最优传输的因果推断框架"""

    def __init__(self, adata, drug_key='pert_iname_x', control_name=None):
        """
        初始化CausalOT框架

        Args:
            adata: 包含潜在表示的AnnData对象
            drug_key: 药物名称的注释键
            control_name: 对照组的名称，如果为None则自动检测
        """
        self.adata = adata
        self.drug_key = drug_key

        # 提取药物信息
        self.drugs = sorted(adata.obs[drug_key].unique().tolist())

        # 识别对照组
        if control_name is None:
            self.control = self._identify_control()
        else:
            if control_name not in self.drugs:
                raise ValueError(f"Control name {control_name} not found in data")
            self.control = control_name

        print(f"Using {self.control} as control group")

        # 储存OT映射和结果
        self.mappings = {}
        self.counterfactuals = {}
        self.treatment_effects = {}

    def _identify_control(self):
        """自动识别对照组"""
        control_terms = ['DMSO', 'Vehicle', 'Control', 'control', 'ctrl', 'CTRL', 'Untreated', 'untreated']

        for term in control_terms:
            if term in self.drugs:
                return term

        # 如果没找到，使用第一个药物作为对照
        return self.drugs[0]

    def compute_treatment_mappings(self, reg=1.0):
        """计算从对照组到各处理组的映射"""
        # 获取对照组数据
        control_mask = (self.adata.obs[self.drug_key] == self.control).values
        if np.sum(control_mask) < 5:
            raise ValueError(f"Insufficient control samples: {np.sum(control_mask)}")

        control_data = self.adata.X[control_mask]

        # 为每种药物计算映射
        for drug in self.drugs:
            if drug == self.control:
                continue

            # 获取药物处理数据
            drug_mask = (self.adata.obs[self.drug_key] == drug).values
            if np.sum(drug_mask) < 5:
                print(f"Skipping {drug}: insufficient samples ({np.sum(drug_mask)})")
                continue

            drug_data = self.adata.X[drug_mask]

            # 计算最优传输
            try:
                P = compute_optimal_transport(control_data, drug_data, reg=reg)
                self.mappings[drug] = P
                print(f"Computed mapping for {drug}: {P.shape}")
            except Exception as e:
                print(f"Error computing mapping for {drug}: {e}")

        return self.mappings

    def predict_counterfactuals(self):
        """预测反事实结果"""
        control_mask = (self.adata.obs[self.drug_key] == self.control).values
        control_data = self.adata.X[control_mask]

        for drug, P in self.mappings.items():
            drug_mask = (self.adata.obs[self.drug_key] == drug).values
            drug_data = self.adata.X[drug_mask]

            # 计算重心映射得到反事实预测
            counterfactuals = compute_barycentric_mapping(control_data, drug_data, P)
            self.counterfactuals[drug] = counterfactuals

        return self.counterfactuals

    def compute_treatment_effects(self):
        """计算各种处理效应"""
        control_mask = (self.adata.obs[self.drug_key] == self.control).values
        control_data = self.adata.X[control_mask]

        if issparse(control_data):
            control_data = control_data.toarray()

        # 计算控制组均值
        control_mean = np.mean(control_data, axis=0)

        for drug in self.counterfactuals:
            # 获取反事实结果
            cf_data = self.counterfactuals[drug]

            # 计算平均处理效应(ATE)
            cf_mean = np.mean(cf_data, axis=0)
            ate = cf_mean - control_mean

            # 计算处理效应范数(ATEn)
            ate_norm = np.linalg.norm(ate)

            # 计算个体处理效应(ITE)
            ite = cf_data - control_data

            # 存储结果
            self.treatment_effects[drug] = {
                'ATE': ate,
                'ATE_norm': ate_norm,
                'ITE': ite
            }

        return self.treatment_effects

    def create_counterfactual_anndata(self):
        """
        创建包含所有样本反事实预测的AnnData对象，并保持与原始潜在空间相同维度

        返回:
        cf_adata: 包含反事实预测和因果效应的完整AnnData对象
        """
        if not self.counterfactuals:
            raise ValueError("Counterfactuals not computed yet. Run predict_counterfactuals() first.")

        # 复制原始AnnData对象以保持所有维度和结构
        cf_adata = self.adata.copy()

        # 准备存储反事实预测的数组（与原始X相同形状）
        cf_matrix = np.zeros_like(cf_adata.X)
        if issparse(cf_matrix):
            cf_matrix = cf_matrix.toarray()

        # 准备记录因果效应的数组

        effect_size = np.zeros(cf_adata.shape[0])
        counterfactual_drug = np.array(['None'] * cf_adata.shape[0], dtype=object)

        # 获取控制组数据
        control_mask = (cf_adata.obs[self.drug_key] == self.control).values
        control_indices = np.where(control_mask)[0]
        control_data = self.adata.X[control_mask]
        if issparse(control_data):
            control_data = control_data.toarray()

        # 1. 为控制组样本生成反事实预测
        for drug, cf in self.counterfactuals.items():
            drug_mask = (cf_adata.obs[self.drug_key] == drug).values
            drug_indices = np.where(drug_mask)[0]

            # 控制组 -> 药物处理的反事实
            cf_matrix[control_indices] = cf
            counterfactual_drug[control_indices] = drug

            # 计算处理效应（反事实与实际的距离）
            effect_size[control_indices] = np.linalg.norm(
                cf - control_data, axis=1
            )

            # 2. 处理组 -> 控制组的反事实（如果可能）
            try:
                drug_data = cf_adata.X[drug_mask]
                if issparse(drug_data):
                    drug_data = drug_data.toarray()

                # 计算反向映射（从处理组到控制组）
                reverse_P = compute_optimal_transport(drug_data, control_data, reg=1.0)
                cf_drug_to_control = compute_barycentric_mapping(drug_data, control_data, reverse_P)


                # 存储处理组的反事实预测
                cf_matrix[drug_indices] = cf_drug_to_control
                counterfactual_drug[drug_indices] = self.control

                # 计算处理效应
                effect_size[drug_indices] = np.linalg.norm(
                    drug_data - cf_drug_to_control, axis=1
                )
            except Exception as e:
                print(f"无法为{drug}计算反向映射: {e}")

        # 将反事实矩阵添加到AnnData对象中
        cf_adata.obsm['X_counterfactual'] = cf_matrix

        # 添加因果效应指标
        cf_adata.obs['causal_effect_size'] = effect_size
        cf_adata.obs['counterfactual_drug'] = counterfactual_drug
        cf_adata.obs['counterfactual_state'] = 'treated'
        cf_adata.obs.loc[~control_mask, 'counterfactual_state'] = 'control'

        # 添加汇总指标
        cf_adata.uns['causal_metrics'] = {
            'ATE': np.mean(effect_size),
            'ATE_control': np.mean(effect_size[control_mask]),
            'ATE_treated': np.mean(effect_size[~control_mask])
        }

        print(f"生成了维度为{cf_adata.shape}的反事实AnnData对象")
        print(f"平均处理效应(ATE): {cf_adata.uns['causal_metrics']['ATE']:.4f}")

        return cf_adata

