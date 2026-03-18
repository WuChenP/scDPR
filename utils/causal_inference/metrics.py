import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from scipy.stats import wasserstein_distance


def compute_average_treatment_effect(causal_model):
    """计算平均处理效应(ATE)"""
    if not causal_model.treatment_effects:
        causal_model.compute_treatment_effects()

    ate_results = {}
    for drug, effects in causal_model.treatment_effects.items():
        ate_results[drug] = effects['ATE_norm']

    return ate_results


def compute_counterfactual_predictions(causal_model):
    """评估反事实预测的质量"""
    # 获取所有药物的实际数据
    results = {}

    for drug in causal_model.drugs:
        if drug == causal_model.control or drug not in causal_model.counterfactuals:
            continue

        # 获取药物的反事实预测
        cf_predictions = causal_model.counterfactuals[drug]

        # 获取实际药物数据
        drug_mask = (causal_model.adata.obs[causal_model.drug_key] == drug).values
        actual_data = causal_model.adata.X[drug_mask]

        if isinstance(actual_data, np.ndarray) and len(actual_data.shape) == 2:
            actual_mean = np.mean(actual_data, axis=0)
            cf_mean = np.mean(cf_predictions, axis=0)

            # 计算R²
            r2 = r2_score(actual_mean, cf_mean)

            # 计算Wasserstein距离
            actual_sample = actual_data[np.random.choice(actual_data.shape[0],
                                                         min(1000, actual_data.shape[0]),
                                                         replace=False)]
            cf_sample = cf_predictions[np.random.choice(cf_predictions.shape[0],
                                                        min(1000, cf_predictions.shape[0]),
                                                        replace=False)]

            wass_dists = []
            for i in range(actual_sample.shape[1]):
                wass_dist = wasserstein_distance(actual_sample[:, i], cf_sample[:, i])
                wass_dists.append(wass_dist)

            wass_dist = np.mean(wass_dists)

            results[drug] = {
                'r2': r2,
                'wasserstein': wass_dist
            }

    return results


def compute_causal_accuracy(causal_model, correlation_threshold=0.7):
    """计算因果准确性得分"""
    if not causal_model.counterfactuals:
        raise ValueError("Counterfactuals not computed yet")

    # 计算反事实预测与实际数据的相关性
    causal_accuracy = {}

    for drug in causal_model.drugs:
        if drug == causal_model.control or drug not in causal_model.counterfactuals:
            continue

        # 获取反事实预测
        cf_predictions = causal_model.counterfactuals[drug]
        cf_mean = np.mean(cf_predictions, axis=0)

        # 获取实际数据
        drug_mask = (causal_model.adata.obs[causal_model.drug_key] == drug).values
        actual_data = causal_model.adata.X[drug_mask]
        actual_mean = np.mean(actual_data, axis=0)

        # 计算相关性
        corr = np.corrcoef(cf_mean, actual_mean)[0, 1]

        # 计算准确性得分
        if corr > correlation_threshold:
            accuracy = (corr - correlation_threshold) / (1 - correlation_threshold)
        else:
            accuracy = 0

        causal_accuracy[drug] = accuracy

    return causal_accuracy


def compute_treatment_response_divergence(causal_model):
    """计算处理响应偏离度"""
    if not causal_model.treatment_effects:
        causal_model.compute_treatment_effects()

    # 获取所有处理效应
    all_effects = []
    for drug, effects in causal_model.treatment_effects.items():
        all_effects.append(effects['ATE'])

    if not all_effects:
        return {}

    # 计算效应矩阵和两两距离
    effect_matrix = np.vstack(all_effects)
    drugs = list(causal_model.treatment_effects.keys())

    divergence_scores = {}
    for i, drug in enumerate(drugs):
        # 计算该药物与其他药物效应的平均距离
        distances = []
        for j, other_drug in enumerate(drugs):
            if i == j:
                continue
            dist = np.linalg.norm(effect_matrix[i] - effect_matrix[j])
            distances.append(dist)

        if distances:
            divergence_scores[drug] = np.mean(distances)

    return divergence_scores


def compute_cell_specific_effects(causal_model, cell_type_key=None):
    """计算细胞类型特异性效应"""
    if cell_type_key is None or cell_type_key not in causal_model.adata.obs:
        return None

    # 获取控制组的数据和细胞类型
    control_mask = (causal_model.adata.obs[causal_model.drug_key] == causal_model.control).values
    control_indices = np.where(control_mask)[0]
    control_cells = causal_model.adata.obs.iloc[control_indices]

    # 按细胞类型分组
    cell_types = sorted(causal_model.adata.obs[cell_type_key].unique().tolist())

    cell_specific_effects = {}
    for cell_type in cell_types:
        cell_specific_effects[cell_type] = {}

        # 获取该细胞类型的控制组样本
        type_mask = (control_cells[cell_type_key] == cell_type).values
        type_indices = np.where(type_mask)[0]

        if len(type_indices) < 5:
            continue

        for drug, cf in causal_model.counterfactuals.items():
            # 提取该细胞类型的反事实预测
            cf_cells = cf[type_indices]

            # 提取对应的控制组数据
            control_data = causal_model.adata.X[control_indices[type_indices]]

            if isinstance(control_data, np.ndarray) and len(control_data.shape) == 2:
                # 计算处理效应
                ite = cf_cells - control_data
                ate = np.mean(ite, axis=0)
                ate_norm = np.linalg.norm(ate)

                cell_specific_effects[cell_type][drug] = ate_norm

    return cell_specific_effects
