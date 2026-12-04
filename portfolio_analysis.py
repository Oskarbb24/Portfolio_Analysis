import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def calculate_holdings(transactions, df_tickers):
    portfolio_holdings = transactions.pivot(index="Date", columns="Symbol", values="Quantity").fillna(0)
    return portfolio_holdings.cumsum().round(6).reindex(df_tickers.index, method='ffill').fillna(0)
    
def calculate_daily_returns(transactions, df_tickers, holdings):
    flows = transactions.groupby('Date')['Cash_Flow_USD'].sum()
    position = df_tickers.index.searchsorted(flows.index)
    flows = flows[position < len(df_tickers.index)]                  
    next_trading_day = df_tickers.index[position[position < len(df_tickers.index)]]
    flows = flows.groupby(next_trading_day).sum().reindex(df_tickers.index, fill_value=0)

    portfolio_value = (df_tickers * holdings).sum(axis=1)
    prev_value = portfolio_value.shift(1, fill_value=0)
    daily_returns = (portfolio_value - prev_value - flows) / (prev_value + flows)

    return pd.DataFrame({
        'Daily_returns': daily_returns,
        'Portfolio_value_USD': portfolio_value,
        }).fillna(0)

def get_current_positions(holdings, df_tickers):
    quantities = holdings.iloc[-1]
    quantities = quantities[quantities.abs() > 1e-9]

    values = quantities * df_tickers.iloc[-1][quantities.index]
    return pd.DataFrame({
        'Quantity': quantities,
        'Value_USD': values,
        'Weight': values / values.sum()
    })

def calculate_realized_pnl(transactions):
    realized = 0.0
    cost_basis = {}                                   

    for _, row in transactions.sort_values('Date').iterrows():
        symbol = row['Symbol'] 
        qty  =  row['Quantity']
        cash = row['Cash_Flow_USD']
        held_qty, held_cost = cost_basis.get(symbol, (0.0, 0.0))

        if qty > 0:                                   
            cost_basis[symbol] = (held_qty + qty, held_cost + cash)
        else:                                         
            avg_cost = held_cost / held_qty
            sold = -qty
            realized += -cash - avg_cost * sold
            cost_basis[symbol] = (held_qty - sold, held_cost - avg_cost * sold)

    remaining_cost = sum(cost for _, cost in cost_basis.values())
    return realized, remaining_cost

def calculate_metrics(df_daily_returns, benchmark_returns, r):
    r_daily = r / 252
    returns = df_daily_returns['Daily_returns']
    
    annual_return = returns.mean() * 252 # arithmetic, for Sharpe/Sortino ratio
    sigma_annual = returns.std() * np.sqrt(252)

    wealth = (1 + returns).cumprod()
    geometric_return =wealth.iloc[-1] ** (252/ len(returns)) - 1 # geometric return
    
    sharpe_ratio = (annual_return - r) / sigma_annual

    downside = np.minimum(0, returns - r_daily)
    downside_deviation = np.sqrt((downside ** 2).mean()) * np.sqrt(252)
    sortino_ratio = (annual_return - r) / downside_deviation

    max_drawdown = ((wealth / wealth.cummax()) - 1).min()

    df_capm = pd.concat([returns, benchmark_returns], axis=1, keys=['Portfolio', 'Benchmark']).dropna()
    portfolio_excess = df_capm['Portfolio'] - r_daily
    benchmark_excess = df_capm['Benchmark'] - r_daily

    covariance_matrix = np.cov(portfolio_excess, benchmark_excess)
    beta = covariance_matrix[0, 1] / covariance_matrix[1, 1]

    alpha_annual = (portfolio_excess.mean() - beta * benchmark_excess.mean()) * 252

    r_squared = (df_capm['Portfolio'].corr(df_capm['Benchmark'])) **2

    return {
        'Annual Return (arithmetic)': annual_return,
        'Annual Return (geometric)': geometric_return,
        'Annual Volatility': sigma_annual,
        'Sharpe Ratio': sharpe_ratio,
        'Sortino Ratio': sortino_ratio,
        'Max Drawdown': max_drawdown,
        'Beta': beta,
        'Alpha (Annual)': alpha_annual,
        'R²': r_squared,
    }


def plot_cumulative_return(df_daily_returns, benchmark_returns, benchmark_symbol):
    portfolio = (1 + df_daily_returns['Daily_returns']).cumprod() - 1
    benchmark = (1 + benchmark_returns.fillna(0)).cumprod() - 1

    plt.figure(figsize=(10, 4))
    plt.plot(portfolio * 100, label='Portfolio')
    plt.plot(benchmark * 100, label=benchmark_symbol)
    plt.axhline(0, color='black', linewidth=0.8)
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return (%)')
    plt.title('Cumulative Return')
    plt.legend()
    plt.show()


