import os
import numpy as np
import pandas as pd


def extract_drug_embeddings(adata, drug_key):
    """为每种药物提取嵌入向量"""
    drug_embeddings = {}
    drugs = sorted(adata.obs[drug_key].unique().tolist())

    for drug in drugs:
        # 创建布尔掩码并转换为numpy数组
        mask = (adata.obs[drug_key] == drug).values  # 添加.values转换为numpy数组
        if sum(mask) > 0:
            drug_embeddings[drug] = adata.X[mask]

    return drug_embeddings, drugs


def identify_control_drug(drugs, control_terms=['DMSO', 'Vehicle', 'Control', 'control', 'ctrl', 'CTRL']):
    """识别对照药物"""
    for term in control_terms:
        if term in drugs:
            return term

    # 如果没有找到标准对照药物，返回第一个药物作为参考
    return drugs[0]


def export_results(separation_scores, distance_matrices, drugs, output_dir):
    """导出所有结果"""
    os.makedirs(output_dir, exist_ok=True)

    # 导出分离得分
    for score_type, scores in separation_scores.items():
        df = pd.DataFrame({'drug': list(scores.keys()), 'score': list(scores.values())})
        df = df.sort_values('score', ascending=False)
        df.to_csv(f"{output_dir}/{score_type}_scores.csv", index=False)

    # 导出距离矩阵
    for dist_type, dist_matrix in distance_matrices.items():
        df = pd.DataFrame(dist_matrix, index=drugs, columns=drugs)
        df.to_csv(f"{output_dir}/{dist_type}_distance_matrix.csv")
