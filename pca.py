from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def principal_component_analysis(stock_returns):
    scaler = StandardScaler()
    returns_scaled = scaler.fit_transform(stock_returns)
    
    pca = PCA()
    pca_result = pca.fit_transform(returns_scaled)
    
    pc_index = [f'PC{i+1}' for i in range(pca.n_components_)]

    explained_variance = pd.Series(pca.explained_variance_ratio_, index=pc_index, name='Explained Variance')
    loadings = pd.DataFrame(pca.components_.T, index=stock_returns.columns, columns=pc_index) 
    pc_scores = pd.DataFrame(pca_result, index=stock_returns.index, columns=pc_index)

    return explained_variance, loadings, pc_scores

def plot_principal_analysis(stock_returns, explained_variance, loadings, pc_scores):
    fig, axes = plt.subplots(2, 2, figsize=(14,10))
    
    sns.heatmap(stock_returns.corr(), ax=axes[0,0])
    axes[0, 0].set_title('Correlation Matrix')
    explained_variance.plot(kind='bar', ax=axes[0,1], label='Single')
    explained_variance.cumsum().plot(ax=axes[0, 1], marker='o', color='black', label='Cumulative')
    axes[0, 1].set_title('Explained Variance')
    axes[0, 1].legend()

    loadings['PC1'].sort_values().plot(kind='barh', ax=axes[1, 0])
    axes[1, 0].set_title('PC1 Loadings')
    

    pc_scores['PC1'].cumsum().plot(ax=axes[1, 1])
    axes[1, 1].set_title('PC1 Cumulative Score')

    plt.tight_layout()
    plt.show()