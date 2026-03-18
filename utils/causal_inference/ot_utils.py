import numpy as np
import ot
import scipy.sparse


def cost_matrix(X, Y, p=2):
    """计算两组向量间的代价矩阵"""
    if scipy.sparse.issparse(X):
        X = X.toarray()
    if scipy.sparse.issparse(Y):
        Y = Y.toarray()

    C = ot.dist(X, Y, metric='euclidean')
    return C


def compute_optimal_transport(source, target, reg=1.0, numItermax=2000):
    """计算两个分布间的最优传输映射，增强版具有更好的数值稳定性

    Args:
        source: 源分布数据 (n_samples, n_features)
        target: 目标分布数据 (m_samples, n_features)
        reg: 正则化参数，默认提高到1.0以增强稳定性
        numItermax: 最大迭代次数

    Returns:
        P: 最优传输计划 (n_samples, m_samples)
    """
    if scipy.sparse.issparse(source):
        source = source.toarray()
    if scipy.sparse.issparse(target):
        target = target.toarray()

    # 归一化特征以提高数值稳定性
    source_mean = np.mean(source, axis=0)
    source_std = np.std(source, axis=0) + 1e-8  # 防止除零
    target_mean = np.mean(target, axis=0)
    target_std = np.std(target, axis=0) + 1e-8

    source_norm = (source - source_mean) / source_std
    target_norm = (target - target_mean) / target_std

    # 源分布和目标分布的权重
    a = np.ones(source.shape[0]) / source.shape[0]
    b = np.ones(target.shape[0]) / target.shape[0]

    # 计算代价矩阵
    C = cost_matrix(source_norm, target_norm)

    # 剪裁极端值
    if np.max(C) > 1000:
        C = np.clip(C, 0, np.percentile(C, 95) * 2)

    # 尝试不同的方法计算最优传输
    try:
        # 首先尝试稳定版Sinkhorn
        P = ot.sinkhorn_stabilized(a, b, C, reg, numItermax=numItermax)

        # 检查结果有效性
        if np.isnan(P).any() or np.isinf(P).any():
            raise ValueError("稳定版Sinkhorn结果包含NaN或Inf")

    except Exception as e:
        print(f"稳定版Sinkhorn失败: {e}")
        try:
            # 尝试增大正则化参数
            P = ot.sinkhorn(a, b, C, reg * 5, numItermax=numItermax)

            if np.isnan(P).any() or np.isinf(P).any():
                raise ValueError("增大正则化参数后Sinkhorn结果仍包含NaN或Inf")

        except Exception as e:
            print(f"普通Sinkhorn失败: {e}")
            try:
                # 最后尝试无正则化的EMD (较慢但最稳定)
                print("使用EMD方法计算(可能较慢)")
                P = ot.emd(a, b, C)

            except Exception as e:
                print(f"EMD方法失败: {e}")
                # 最后的回退方案：使用近似方法
                print("使用近似传输计划")
                P = np.zeros((source.shape[0], target.shape[0]))

                # 使用最近邻匹配作为回退策略
                from sklearn.neighbors import NearestNeighbors
                nn = NearestNeighbors(n_neighbors=1).fit(target_norm)
                _, indices = nn.kneighbors(source_norm)

                for i, j in enumerate(indices.flatten()):
                    P[i, j] = 1.0 / source.shape[0]

    return P


def compute_barycentric_mapping(source, target, P):
    """使用最优传输计划计算源数据的重心映射

    Args:
        source: 源分布数据 (n_samples, n_features)
        target: 目标分布数据 (m_samples, n_features)
        P: 最优传输计划 (n_samples, m_samples)

    Returns:
        映射后的源数据
    """
    if scipy.sparse.issparse(source):
        source = source.toarray()
    if scipy.sparse.issparse(target):
        target = target.toarray()

    # 计算映射
    a = np.ones(source.shape[0]) / source.shape[0]
    P_normalized = P / np.sum(P, axis=1, keepdims=True)

    # 计算重心映射
    mapping = np.dot(P_normalized, target)

    return mapping
