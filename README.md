# Portfolio Analysis

Performance, risk and mean-varaince analysis of a stock portfolio based on an Interactive Brokers (IBKR) transaction export. Prices come from Yahoo Finance ('yfinance').
All calculations are done in USD.

## Features

- `data_processing.py` Reads the IBKR CSV, converts non-USD trades to USD, adjusts quantities for stock splits, downloads prices and exchange rates in one request
- `portfolio_analysis.py` returns: daily returns, un/-realized P/L, metrics (arithmetic and geometric return, annual volatiltiy, Sharpe/Sortino ratio, max. drawdown, beta, alpha, R^2) and a cumulative return plot
- `simulation.py` Monte Carlo simulation with geometric Brownian motion, returns: average max. drawdown, Drawdown at Risk (95%) and Conditional Drawdown at Risk (95%)
- `pca.py` Principal component analysis, plots: correlation matirx, explained variance, PC1 loadings and cumualtive score
- `protfolio_optimization.py` CAPM expected returns, plots: efficient frontier for long & short (analytic) and long only ('scipy_minimize'), comaprison of tangency, global minimum variance and current portfolio
- `main.py` runs everything in order

## Data

All prices, stock splits and exchange rates are downloaded from Yahoo Finance in a single request.
The download starts at the **earlier** of:

- **3 years ago:** CAPM betas, the covariance matrix and the PCA are estimated from daily returns.
  Three years (about 750 trading days) give enough observations for a stable estimate,
  while very old data may no longer reflect how the stocks behave today.
- **your first trade:** the portfolio value and returns need prices for every day a position was held.

The length can be changed with the `years` argument of `load_stocks` in `main.py`.

`example_transactions.csv` is a synthetic file (generated with Claude) in the IBKR format. It covers these cases:
- Stock splits: NVDA bought before its 10:1 split (10th June 2024), SNDK bought before its 8:1 split (20th November 2026)
- First trade older tahn 3 years: NVDA (2023), so the download period is extended
- Realized gains/losses: partial sale of AAPL (2 shares were bought, 1 share sold later), BABA was completely sold (Buy and Sell were each split into two partial fills on the same day)
- Partial Fills: For BABA, only one Trade had to pay commission, other one got '-'
- Non-USD stocks: RHM (EUR -> RHM.DE) and NESN (CHF -> NESN:SW), trade prices and daily prices are converted to USD
- Trade on a US holiday: RHM was bought on Presidents Day (16th February 2026)

## Usage

1. Log in to your IBKR account on the website (Client Portal).
2. Go to **Performance & Reports → Transaction History**.
3. Under **Time Period**, click **CUSTOM** and select the whole history of your account
4. Under **Filter**, select only **Buy** and **Sell**.
5. Download the report as **CSV** and save it in the project folder.
6. Set `FILE_PATH` in `main.py` to the name of the file.

## Limitations

- Cash balances, dividends and taxes are not included
- The exchange is derived from the trade currency (EUR -> .DE, CHF -> .SW), Stocks trated in EUR on other excahnges (e.g. ASML in Amsterdam) get the wrong suffix and the programm stops with a 'Missing Prices' error
- Returns are calculated on US trading days, prices of non-US stocks are forward-filled on local holidays
Example: Easter Monday (6th April 2026) the US market was open but Xetra was closed, so RHM.DE keeps its last close from 2nd April 20206.
- Realized P/L uses the average cost method (IBKR uses FIFO)

## Theory

Portfolio_Optimization.pdf contains my handwritten soluions for the exercises featured in 'M. Haugh, Mean-Variance Optimization and the CAPM'.
For example it contains a derivation of the analytic solution of the mean-varaince problem with Lagrange mutipliers.

## Results

Results for `example_transactions.csv`

### Cumulative return
![Cumulative return](images/cumulative_return.png)

### Principal component analysis
![PCA](images/pca.png)

### Efficient frontier
![Efficient frontier](images/efficient_frontier.png)

### Portfolio weights
![Portfolio weights](images/portfolio_weights.png)

### Metrcis
- Net invested:    2,297.41 USD (Transaction cost: 10.41 USD)
- Current value:   3,084.29 USD
- Realized P/L:    100.35 USD
- Unrealized P/L:  686.53 USD
- Total P/L:       786.88 USD

- Annual Return (arithmetic): 0.41006382849366424
- Annual Return (geometric): 0.39784555640946584
- Annual Volatility: 0.38921101255832136
- Sharpe Ratio: 0.925112129091441
- Sortino Ratio: 1.4152762948380189
- Max Drawdown: -0.3595548281227985
- Beta: 1.8086104818397788
- Alpha (Annual): 0.15277495885730266
- R²: 0.5160799532711962

- Results Monte Carlo Simulation
- Average Max Drawdown: -0.36
- Drawdown at Risk (95%): -0.57
- Conditional Drawdown at Risk (95%): -0.62

## Sources

- M. Haugh, Mean-Variance Optmization and the CAPM: https://www.columbia.edu/~mh2078/FoundationsFE/MeanVariance-CAPM.pdf
- https://www.youtube.com/watch?v=o1mCFVt79Y8
- https://www.youtube.com/watch?v=oKJ5Rb3PI-o
