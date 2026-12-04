import pandas as pd
from data_processing import load_transactions, prepare_transactions, load_stocks, adjust_for_splits, SYMBOL
from portfolio_analysis import (calculate_holdings, calculate_daily_returns, get_current_positions, calculate_realized_pnl,
                                calculate_metrics, plot_cumulative_return)
from pca import principal_component_analysis, plot_principal_analysis
from simulation import create_gbm_paths, evaluate_gbm
from portfolio_optimization import capm, summarize_efficient_frontier

FILE_PATH = "example_transactions.csv"
R_F = 0.05
R_M = 0.15
MU = 0.08
SYMBOL = 'SPY'


def main():
    transactions = prepare_transactions(load_transactions(FILE_PATH))
    
    ticker_currency = transactions.groupby('Symbol')['Original Currency'].first()
    start_date = transactions['Date'].min()

    stocks, splits = load_stocks(ticker_currency, start_date, years=3)
    transactions = adjust_for_splits(transactions, splits)

    df_tickers = stocks.loc[start_date:]
    df_tickers = df_tickers[df_tickers[SYMBOL].notna()]   # only days when the US stock market was open
    df_tickers = df_tickers.drop(columns=SYMBOL).ffill()  # fill German holidays using the previous days rate

    holdings = calculate_holdings(transactions, df_tickers)
    
    missing_while_held = df_tickers.isna() & (holdings != 0)
    if missing_while_held.any().any():
        bad = missing_while_held.any()
        raise ValueError(f'Missing prices while position is held: {bad[bad].index.tolist()}')

    df_daily_returns = calculate_daily_returns(transactions, df_tickers, holdings)

    df_positions = get_current_positions(holdings, df_tickers)
    
    benchmark = stocks.loc[(start_date - pd.Timedelta(days=7)):][SYMBOL].squeeze()
    benchmark_returns = benchmark.pct_change(fill_method=None).reindex(df_daily_returns.index)
    
    commission_usd = -transactions['Commission_USD'].sum()
    net_invested_usd = transactions['Cash_Flow_USD'].sum()
    current_value_usd = df_daily_returns['Portfolio_value_USD'].iloc[-1]
    realized_pnl, remaining_cost = calculate_realized_pnl(transactions)
    unrealized_pnl = current_value_usd - remaining_cost

    print(f'Net invested:    {net_invested_usd:,.2f} USD (Transaction cost: {commission_usd:,.2f} USD)')
    print(f'Current value:   {current_value_usd:,.2f} USD')
    print(f'Realized P/L:    {realized_pnl:,.2f} USD')
    print(f'Unrealized P/L:  {unrealized_pnl:,.2f} USD')
    print(f'Total P/L:       {realized_pnl + unrealized_pnl:,.2f} USD')
    print()

    metrics = calculate_metrics(df_daily_returns, benchmark_returns, R_F)    
    for name, metric in metrics.items():
        print(f'{name}: {metric:,.2f}')
        
    S = create_gbm_paths(df_daily_returns, MU, 1, 1000, 'd', 42)
    evaluate_gbm(S)
    
    stock_returns = stocks.pct_change(fill_method=None)
    market_returns = stock_returns[SYMBOL]
    stock_returns = stock_returns[df_positions.index]
    stock_returns_common = stock_returns.dropna()

    explained_variance, loadings, pc_scores = principal_component_analysis(stock_returns_common)
    
    expected_returns = capm(stock_returns, market_returns, R_F, R_M)
    
    plot_cumulative_return(df_daily_returns, benchmark_returns, SYMBOL)
    plot_principal_analysis(stock_returns_common, explained_variance, loadings, pc_scores)
    tangency_weights, gmvp_weights, long_only_tangency_weights, long_only_gmvp_weights = summarize_efficient_frontier(expected_returns, stock_returns_common, R_F, df_positions)

if __name__ == '__main__':
    main()