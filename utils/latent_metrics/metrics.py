import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import scipy.sparse



def compute_wasserstein_distances(drug_embeddings, drugs):
    """计算不同药物组之间的Wasserstein距离"""
    n_drugs = len(drugs)
    dist_matrix = np.zeros((n_drugs, n_drugs))

    for i, drug1 in enumerate(drugs):
        for j, drug2 in enumerate(drugs):
            if i == j:
                dist_matrix[i, j] = 0.0
                continue

            if drug1 not in drug_embeddings or drug2 not in drug_embeddings:
                dist_matrix[i, j] = np.nan
                continue

            embeddings1 = drug_embeddings[drug1]
            embeddings2 = drug_embeddings[drug2]

            # 使用shape[0]代替len()获取稀疏矩阵的行数
            min_samples = min(1000, min(embeddings1.shape[0], embeddings2.shape[0]))
            if min_samples < 10:
                dist_matrix[i, j] = np.nan
                continue

            # 随机采样减少计算量
            if embeddings1.shape[0] > min_samples:
                idx1 = np.random.choice(embeddings1.shape[0], min_samples, replace=False)
                embeddings1 = embeddings1[idx1]

            if embeddings2.shape[0] > min_samples:
                idx2 = np.random.choice(embeddings2.shape[0], min_samples, replace=False)
                embeddings2 = embeddings2[idx2]

            # 转换为密集矩阵进行计算(稀疏矩阵不能直接用于wasserstein_distance)
            if scipy.sparse.issparse(embeddings1):
                embeddings1 = embeddings1.toarray()
            if scipy.sparse.issparse(embeddings2):
                embeddings2 = embeddings2.toarray()

            # 计算每个维度的Wasserstein距离并求均值
            dim = embeddings1.shape[1]
            w_dists = []

            for d in range(dim):
                w_dist = wasserstein_distance(embeddings1[:, d], embeddings2[:, d])
                w_dists.append(w_dist)

            # 平均Wasserstein距离
            dist_matrix[i, j] = np.mean(w_dists)

    return dist_matrix


def compute_mmd_distances(drug_embeddings, drugs, gamma=1.0):
    """计算不同药物组之间的最大均值差异(MMD)距离"""
    n_drugs = len(drugs)
    dist_matrix = np.zeros((n_drugs, n_drugs))

    def gaussian_kernel(x, y, gamma):
        dist = np.sum((x[:, np.newaxis, :] - y[np.newaxis, :, :]) ** 2, axis=2)
        return np.exp(-gamma * dist)

    for i, drug1 in enumerate(drugs):
        for j, drug2 in enumerate(drugs):
            if i == j:
                dist_matrix[i, j] = 0.0
                continue

            if drug1 not in drug_embeddings or drug2 not in drug_embeddings:
                dist_matrix[i, j] = np.nan
                continue

            embeddings1 = drug_embeddings[drug1]
            embeddings2 = drug_embeddings[drug2]

            # 确保有足够的样本
            min_samples = min(500, min(embeddings1.shape[0], embeddings2.shape[0]))
            if min_samples < 10:
                dist_matrix[i, j] = np.nan
                continue

            # 随机采样减少计算量
            if embeddings1.shape[0] > min_samples:
                idx1 = np.random.choice(embeddings1.shape[0], min_samples, replace=False)
                embeddings1 = embeddings1[idx1]

            if embeddings2.shape[0] > min_samples:
                idx2 = np.random.choice(embeddings2.shape[0], min_samples, replace=False)
                embeddings2 = embeddings2[idx2]

            try:
                # 计算MMD距离
                K_XX = gaussian_kernel(embeddings1, embeddings1, gamma)
                K_YY = gaussian_kernel(embeddings2, embeddings2, gamma)
                K_XY = gaussian_kernel(embeddings1, embeddings2, gamma)

                mmd = np.mean(K_XX) + np.mean(K_YY) - 2 * np.mean(K_XY)
                dist_matrix[i, j] = mmd
            except:
                dist_matrix[i, j] = np.nan

    return dist_matrix


def compute_silhouette_scores(adata, drug_embeddings, drugs, drug_key):
    """计算每种药物相对于其他药物的轮廓分数"""
    scores = {}

    for drug in drugs:
        if drug not in drug_embeddings:
            scores[drug] = np.nan
            continue

        drug_samples = drug_embeddings[drug]

        # 确保有足够的样本
        if drug_samples.shape[0] < 10:
            scores[drug] = np.nan
            continue

        # 为该药物创建标签
        drug_mask = (adata.obs[drug_key] == drug).values
        other_mask = (adata.obs[drug_key] != drug).values

        if sum(other_mask) < 10:
            scores[drug] = np.nan
            continue

        # 创建二分类标签
        labels = np.zeros(len(adata))
        labels[drug_mask] = 1

        # 计算轮廓分数
        try:
            # 只考虑药物和非药物样本
            valid_mask = drug_mask | other_mask
            valid_X = adata.X[valid_mask]
            valid_labels = labels[valid_mask]

            # 确保有两个或更多类别
            if len(np.unique(valid_labels)) < 2:
                scores[drug] = np.nan
                continue

            # 计算轮廓分数
            sil_score = silhouette_score(valid_X, valid_labels)
            scores[drug] = sil_score
        except Exception as e:
            print(f"Error computing silhouette score for {drug}: {e}")
            scores[drug] = np.nan

    return scores


def compute_davies_bouldin_scores(adata, drug_embeddings, drugs, drug_key):
    """计算每种药物相对于其他药物的Davies-Bouldin指数"""
    scores = {}

    for drug in drugs:
        if drug not in drug_embeddings:
            scores[drug] = np.nan
            continue

        drug_samples = drug_embeddings[drug]

        # 确保有足够的样本
        if drug_samples.shape[0] < 10:
            scores[drug] = np.nan
            continue

        # 为该药物创建标签
        drug_mask = (adata.obs[drug_key] == drug)
        other_mask = (adata.obs[drug_key] != drug)

        if sum(other_mask) < 10:
            scores[drug] = np.nan
            continue

        # 创建二分类标签
        labels = np.zeros(len(adata))
        labels[drug_mask] = 1

        # 计算Davies-Bouldin指数
        try:
            # 只考虑药物和非药物样本
            valid_mask = drug_mask | other_mask
            valid_X = adata.X[valid_mask]
            valid_labels = labels[valid_mask]

            # 确保有两个或更多类别
            if len(np.unique(valid_labels)) < 2:
                scores[drug] = np.nan
                continue

            # 计算Davies-Bouldin指数（较小值表示更好的分离）
            db_score = davies_bouldin_score(valid_X, valid_labels)
            # 转换为分离度量（值越大表示分离越好）
            scores[drug] = 1.0 / (1.0 + db_score)
        except Exception as e:
            print(f"Error computing Davies-Bouldin score for {drug}: {e}")
            scores[drug] = np.nan

    return scores


def compute_calinski_harabasz_scores(adata, drug_embeddings, drugs, drug_key):
    """计算每种药物相对于其他药物的Calinski-Harabasz指数"""
    scores = {}

    for drug in drugs:
        if drug not in drug_embeddings:
            scores[drug] = np.nan
            continue

        drug_samples = drug_embeddings[drug]

        # 确保有足够的样本
        if drug_samples.shape[0] < 10:
            scores[drug] = np.nan
            continue

        # 为该药物创建标签
        drug_mask = (adata.obs[drug_key] == drug)
        other_mask = (adata.obs[drug_key] != drug)

        if sum(other_mask) < 10:
            scores[drug] = np.nan
            continue

        # 创建二分类标签
        labels = np.zeros(len(adata))
        labels[drug_mask] = 1

        # 计算Calinski-Harabasz指数
        try:
            # 只考虑药物和非药物样本
            valid_mask = drug_mask | other_mask
            valid_X = adata.X[valid_mask]
            valid_labels = labels[valid_mask]

            # 确保有两个或更多类别
            if len(np.unique(valid_labels)) < 2:
                scores[drug] = np.nan
                continue

            # 计算Calinski-Harabasz指数（值越大表示分离越好）
            ch_score = calinski_harabasz_score(valid_X, valid_labels)
            scores[drug] = ch_score
        except Exception as e:
            print(f"Error computing Calinski-Harabasz score for {drug}: {e}")
            scores[drug] = np.nan

    return scores


def compute_counterfactual_distances(drug_embeddings, drugs, control_drug):
    """计算基于反事实分析的距离度量"""
    # 获取对照组数据
    if control_drug not in drug_embeddings:
        print(f"Control drug {control_drug} not found in embeddings")
        return {}

    control_embeddings = drug_embeddings[control_drug]

    cf_distances = {}

    for drug in drugs:
        if drug == control_drug or drug not in drug_embeddings:
            continue

        drug_embeddings_samples = drug_embeddings[drug]

        # 确保有足够的样本
        min_samples = min(control_embeddings.shape[0], drug_embeddings_samples.shape[0])
        if min_samples < 10:
            cf_distances[drug] = np.nan
            continue

        # 随机采样等量的对照和处理样本
        idx_control = np.random.choice(control_embeddings.shape[0], min_samples, replace=False)
        idx_drug = np.random.choice(drug_embeddings_samples.shape[0], min_samples, replace=False)

        control_subset = control_embeddings[idx_control]
        drug_subset = drug_embeddings_samples[idx_drug]

        # 计算平均欧氏距离
        distances = np.sqrt(np.sum((drug_subset - control_subset) ** 2, axis=1))
        cf_distances[drug] = np.mean(distances)

    return cf_distances


def compute_causal_effect_score(drug_embeddings, drugs, control_drug):
    """计算因果效应得分，衡量潜在空间的药物响应分离程度"""
    # 获取对照组数据
    if control_drug not in drug_embeddings:
        print(f"Control drug {control_drug} not found in embeddings")
        return {}

    control_embeddings = drug_embeddings[control_drug]

    causal_scores = {}

    for drug in drugs:
        if drug == control_drug or drug not in drug_embeddings:
            continue

        drug_embeddings_samples = drug_embeddings[drug]

        # 确保有足够的样本
        if drug_embeddings_samples.shape[0] < 10 or control_embeddings.shape[0] < 10:
            causal_scores[drug] = np.nan
            continue

        # 为简化计算，计算两个分布之间的平均向量差异作为因果效应估计
        control_mean = np.mean(control_embeddings, axis=0)
        drug_mean = np.mean(drug_embeddings_samples, axis=0)

        # 计算平均处理效应(ATE)的范数作为因果效应得分
        ate = drug_mean - control_mean
        causal_effect = np.linalg.norm(ate)

        causal_scores[drug] = causal_effect

    return causal_scores


def compute_composite_separation_score(separation_scores, drugs, control_drug):
    """计算综合分离得分，结合多个指标"""
    # 收集所有药物的所有得分
    composite_scores = {}

    # 归一化每种得分
    norm_scores = {}

    for score_type in ['silhouette', 'davies_bouldin', 'calinski_harabasz',
                       'counterfactual_distance', 'causal_effect']:
        if score_type not in separation_scores:
            continue

        scores = separation_scores[score_type]

        # 过滤掉NaN值
        valid_scores = {k: v for k, v in scores.items() if not np.isnan(v)}

        if len(valid_scores) == 0:
            continue

        # 归一化得分到0-1范围
        min_score = min(valid_scores.values())
        max_score = max(valid_scores.values())

        if max_score == min_score:
            norm_scores[score_type] = {k: 1.0 for k in valid_scores.keys()}
        else:
            norm_scores[score_type] = {k: (v - min_score) / (max_score - min_score)
                                       for k, v in valid_scores.items()}

    # 计算加权得分
    for drug in drugs:
        if drug == control_drug:
            continue

        weighted_sum = 0.0
        weight_sum = 0.0

        # 权重配置
        weights = {
            'silhouette': 1.0,
            'davies_bouldin': 0.8,
            'calinski_harabasz': 1.0,
            'counterfactual_distance': 1.5,
            'causal_effect': 2.0
        }

        for score_type, weight in weights.items():
            if score_type in norm_scores and drug in norm_scores[score_type]:
                weighted_sum += weight * norm_scores[score_type][drug]
                weight_sum += weight

        if weight_sum > 0:
            composite_scores[drug] = weighted_sum / weight_sum
        else:
            composite_scores[drug] = np.nan

    return composite_scores
