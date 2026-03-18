import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import umap
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


def visualize_distance_matrix(dist_matrix, drugs, distance_type='wasserstein', save_path=None):
    """可视化距离矩阵"""
    # 过滤掉药物太多的情况
    if len(drugs) > 30:
        # 找出具有最高平均距离的药物
        mean_distances = np.nanmean(dist_matrix, axis=1)
        top_indices = np.argsort(mean_distances)[-30:]
        dist_matrix = dist_matrix[top_indices][:, top_indices]
        labels = [drugs[i] for i in top_indices]
    else:
        labels = drugs

    plt.figure(figsize=(12, 10))
    sns.heatmap(dist_matrix, xticklabels=labels, yticklabels=labels,
                cmap='viridis', annot=False, square=True)
    plt.title(f"{distance_type.capitalize()} Distance Between Drug Treatments")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def visualize_separation_scores(scores, score_type='silhouette', top_n=20, save_path=None):
    """可视化药物分离得分"""
    # 转换为DataFrame
    df = pd.DataFrame({'drug': list(scores.keys()), 'score': list(scores.values())})
    df = df.dropna()

    # 选择top N分数
    df = df.sort_values('score', ascending=False).head(top_n)

    plt.figure(figsize=(12, 8))
    sns.barplot(data=df, x='score', y='drug', palette='viridis')
    plt.title(f"Top {top_n} Drugs by {score_type.replace('_', ' ').title()} Score")
    plt.xlabel(f"{score_type.replace('_', ' ').title()} Score")
    plt.ylabel("Drug")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def visualize_latent_space(adata, drug_key, dim_reduction='umap', save_path=None, control_drug=None, top_drugs=None):
    """可视化潜在空间"""
    # 降维
    if dim_reduction == 'pca':
        reducer = PCA(n_components=2)
        embeddings_2d = reducer.fit_transform(adata.X)
    elif dim_reduction == 'tsne':
        reducer = TSNE(n_components=2, random_state=42)
        embeddings_2d = reducer.fit_transform(adata.X)
    elif dim_reduction == 'umap':
        reducer = umap.UMAP(random_state=42)
        embeddings_2d = reducer.fit_transform(adata.X)

    # 创建DataFrame
    df = pd.DataFrame({
        'UMAP1': embeddings_2d[:, 0],
        'UMAP2': embeddings_2d[:, 1],
        'drug': adata.obs[drug_key].values,
    })

    # 如果药物太多，只显示指定药物
    if top_drugs is not None:
        if control_drug is not None and control_drug not in top_drugs:
            top_drugs.append(control_drug)

        mask = df['drug'].isin(top_drugs)
        plot_df = df[mask]
    elif len(df['drug'].unique()) > 16:
        print("Too many drugs, only showing top 15 and control drug")
        # 获取最频繁的15种药物
        top_drugs = df['drug'].value_counts().nlargest(15).index.tolist()
        if control_drug is not None and control_drug not in top_drugs:
            top_drugs.append(control_drug)

        mask = df['drug'].isin(top_drugs)
        plot_df = df[mask]
    else:
        plot_df = df

    plt.figure(figsize=(14, 12))
    sns.scatterplot(
        data=plot_df,
        x='UMAP1',
        y='UMAP2',
        hue='drug',
        palette='tab20',
        alpha=0.7,
        s=10
    )

    plt.title(f"Latent Space Visualization ({dim_reduction.upper()})")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
