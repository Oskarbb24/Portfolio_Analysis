import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt


def capm(stock_returns, market_returns, r, Rm):
    betas = {}

    for column in stock_returns.columns:
        mask = stock_returns[column].notna() & market_returns.notna()
        covariance = stock_returns[column][mask].cov(market_returns[mask])
        betas[column] = covariance / market_returns[mask].var()

    betas = pd.Series(betas)
    expected_returns =  r + betas * (Rm - r)

    return expected_returns

def efficient_frontier(expected_returns, stock_returns_common, r):
    covariance_matrix = stock_returns_common.cov() * 252
    covariance_matrix_inv = np.linalg.inv(covariance_matrix)
    ones = np.ones(len(expected_returns))
    p = np.linspace(r + 0.001, 1, 2000)

    variance_min = ((p - r)**2) / ((expected_returns - r * ones).T @ covariance_matrix_inv @ (expected_returns - r*ones))

    xi = variance_min / (p-r)

    optimal_weights = np.zeros((len(xi), len(expected_returns)))
    
    for i in range(len(xi)):
        optimal_weights[i] = xi[i] * covariance_matrix_inv @ (expected_returns - r*ones)

    A = expected_returns.T @ covariance_matrix_inv @ expected_returns
    B = expected_returns.T @ covariance_matrix_inv @ ones
    C = ones.T @ covariance_matrix_inv @ ones

    g = 1/(A*C-B**2) * covariance_matrix_inv @ (A*ones - B*expected_returns)  
    h = 1/(A*C-B**2) * covariance_matrix_inv @ (C*expected_returns-B*ones)

    W = np.asarray(g) + np.outer(p, h)              

    returns = W @ expected_returns.values           
    std = np.sqrt(((W @ covariance_matrix.values) * W).sum(axis=1))
    index = np.argmin(np.abs(optimal_weights.sum(axis=1)-1))

    p_tangency = p[index]
    std_tangency = np.sqrt(variance_min[index])  

    optimal_portfolio = pd.Series(optimal_weights[index], index=expected_returns.index)

    mask = returns >= B/C

    weights_gmvp = pd.Series(np.asarray(g) + B/C * np.asarray(h), index=expected_returns.index)
    std_gmvp = np.sqrt(1/C)

    return {
        'std': std[mask],
        'returns': returns[mask],
        'std_line': np.sqrt(variance_min),
        'returns_line': p,
        'std_tangency': std_tangency,
        'p_tangency': p_tangency,
        'weights': optimal_portfolio,
        'weights_gmvp': weights_gmvp,
        'std_gvmp': std_gmvp
    }

def long_only_efficient_frontier(expected_returns, stock_returns_common, r):
    covariance_matrix = (stock_returns_common.cov() * 252).values
    n = len(expected_returns)

    def objective(w):
        return 0.5 * w @covariance_matrix @ w

    def gradient(w):
        return covariance_matrix @ w

    constraints = (
        {'type': 'eq', 'fun': lambda w: w @ expected_returns.values - p},
        {'type': 'eq', 'fun': lambda w: w.sum() - 1},
    )

    bounds = [(0, 1)] * n
    w0 = np.ones(n) / n

    res_gmvp = minimize(objective, w0, jac=gradient, method='SLSQP',
                    bounds=bounds,
                    constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}])
    p_min = res_gmvp.x @ expected_returns.values
    p_max = expected_returns.max()

    p_grid = np.linspace(p_min, p_max, 100)

    std = []
    weights = []

    for p in p_grid:
        result = minimize(objective, w0, jac=gradient, method='SLSQP', bounds=bounds, constraints=constraints)
    
        if result.success:
            std.append(np.sqrt(result.x @ covariance_matrix @ result.x))
            weights.append(result.x)

    std = np.array(std)
    weights = np.array(weights)
    returns = weights @ expected_returns.values

    sharpe_ratios = (returns - r) / std
    index = np.argmax(sharpe_ratios)
    optimal_portfolio = pd.Series(weights[index], index=expected_returns.index)

    std_line = np.linspace(0, std.max(), 200)
    returns_line = r + sharpe_ratios[index] * std_line

    weights_gmvp = pd.Series(res_gmvp.x, index=expected_returns.index)
    std_gmvp = np.sqrt(res_gmvp.x @ covariance_matrix @ res_gmvp.x)
    
    return {
        'std': std,
        'returns': returns,
        'std_line': std_line,
        'returns_line': returns_line,
        'std_tangency': std[index],
        'p_tangency': returns[index],
        'weights': optimal_portfolio,
        'weights_gmvp': weights_gmvp,
        'std_gmvp': std_gmvp 
    }

def summarize_efficient_frontier(expected_returns, stock_returns_common, r, df_positions):
    covariance_matrix = stock_returns_common.cov() * 252
    frontier = efficient_frontier(expected_returns, stock_returns_common, r)
    long_only_frontier = long_only_efficient_frontier(expected_returns, stock_returns_common, r)

    current_portfolio_w = df_positions['Weight'].reindex(expected_returns.index).fillna(0)
    std_current_portfolio = np.sqrt(current_portfolio_w.T @ covariance_matrix @ current_portfolio_w)
    returns_current_portfolio = current_portfolio_w @ expected_returns.values 

    plot_efficient_frontier(frontier, long_only_frontier, std_current_portfolio, returns_current_portfolio)
    plot_portfolio_weights(frontier, long_only_frontier, current_portfolio_w)

    return frontier['weights'], frontier['weights_gmvp'], long_only_frontier['weights'], long_only_frontier['weights_gmvp']

def plot_efficient_frontier(frontier, long_only_frontier, std_current_portfolio, returns_current_portfolio):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)

    axes[0].plot(frontier['std'] * 100, frontier['returns'] * 100, color='blue', label='Frontier without a Riskfree Security')
    axes[0].plot(frontier['std_line'] * 100, frontier['returns_line'] * 100, color='red', label='Frontier with a Riskfree Security')
    axes[0].scatter(frontier['std_tangency'] * 100, frontier['p_tangency'] * 100, zorder=5, color='black', label='Tangency-Portfolio')
    axes[0].scatter(std_current_portfolio * 100, returns_current_portfolio * 100, zorder=5, color='green', label='Current Portfolio')
    axes[0].set_xlabel('volatility (%)')
    axes[0].set_ylabel('return (%)')
    axes[0].set_title('Long & Short Efficient Frontier')
    axes[0].grid(True, linestyle=':')
    axes[0].legend(loc='upper left')

    axes[1].plot(long_only_frontier['std'] * 100, long_only_frontier['returns'] * 100, color='blue', label='Frontier without a Riskfree Security')
    axes[1].plot(long_only_frontier['std_line'] * 100, long_only_frontier['returns_line'] * 100, color='red', label='Frontier with a Riskfree Security')
    axes[1].scatter(long_only_frontier['std_tangency'] * 100, long_only_frontier['p_tangency'] * 100, zorder=5, color='black', label='Tangency-Portfolio')
    axes[1].scatter(std_current_portfolio * 100, returns_current_portfolio * 100, zorder=5, color='green', label='Current Portfolio')
    axes[1].set_xlabel('volatility (%)')
    axes[1].set_ylabel('return (%)')
    axes[1].set_title('Long only Efficient Frontier')
    axes[1].grid(True, linestyle=':')
    axes[1].legend(loc='upper left')


    axes[0].set_xlim(0, long_only_frontier['std'].max() * 100 * 1.1)
    axes[0].set_ylim(0, long_only_frontier['returns'].max() * 100 * 1.3)

    fig.suptitle('The Efficient Frontier')
    plt.tight_layout()
    plt.show()


def plot_portfolio_weights(frontier, long_only_frontier, current_portfolio_w):
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    x = np.arange(len(frontier['weights']))
    width = 0.25
    
    axes[0].bar(x - width, frontier['weights'].values * 100, width, label='Optimal Portfolio')
    axes[0].bar(x, frontier['weights_gmvp'].values * 100, width, label='Global Minimum Variance Portfolio')
    axes[0].bar(x + width, current_portfolio_w.values * 100, width, label='Current Portfolio')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(frontier['weights'].index, rotation=45)
    axes[0].axhline(0, color='black', linewidth=0.8)
    axes[0].set_title('Long & Short Portfolio Weights')
    axes[0].set_xlabel('Asset')
    axes[0].set_ylabel(' Weights (%)')
    axes[0].legend(loc='upper left')

    axes[1].bar(x - width, long_only_frontier['weights'].values * 100, width, label='Optimal Portfolio')
    axes[1].bar(x, long_only_frontier['weights_gmvp'].values * 100, width, label='Global Minimum Variance Portfolio')
    axes[1].bar(x + width, current_portfolio_w.values * 100, width, label='Current Portfolio')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(frontier['weights'].index, rotation=45)
    axes[1].axhline(0, color='black', linewidth=0.8)
    axes[1].set_title('Long only Portfolio Weights')
    axes[1].set_xlabel('Asset')
    axes[1].set_ylabel(' Weights (%)')
    axes[1].legend(loc='upper left')

    fig.suptitle('Portfolio Weights: Current Portfolio vs. GMVP vs. Optimal Portfolio')
    plt.tight_layout()
    plt.show()


