import pandas as pd
import numpy as np
import yfinance as yf

SYMBOL = 'SPY'
STANDARD_CURRENCY = 'USD'
YAHOO_SUFFIX = {
    'EUR': '.DE',
    'CHF': '.SW'
}


def load_transactions(csv_file):
    """Load an IBKR transaction history CSV and convert all trades to USD.
    Prices of non-USD trades are converted to USD with the Yahoo exchange rate
    of the trade date. 'Gross Amount', 'Commission' and 'Net Amount' stay in EUR
    (IBKR base currency). The original trade currency is kept in 'Original Currency'.

    Limitation:
        The Yahoo ticker suffix is derived from the trade currency only
        (see YAHOO_SUFFIX, e.g. EUR -> '.DE', CHF -> '.SW'). Stocks traded in EUR
        on other exchanges (e.g. Paris, Amsterdam) therefore get the wrong suffix.
        Yahoo may then return no data or data for a different security.
    """
    transactions = pd.read_csv(csv_file, sep=',', skiprows=9)
    transactions['Original Currency'] = transactions['Price Currency']
    transactions['Date'] = pd.to_datetime(transactions['Date'])

    not_usd_trades = transactions[transactions['Price Currency'] != 'USD'].copy()
    
    unsupported = set(not_usd_trades['Price Currency']) - set(YAHOO_SUFFIX)
    if unsupported:
        raise ValueError(f'Unsupported currency: {unsupported}')

    if not not_usd_trades.empty:
        exchange_currencys = [STANDARD_CURRENCY + currency + '=X' for currency in not_usd_trades['Price Currency'].unique()]

        start_date = not_usd_trades['Date'].min() - pd.Timedelta(days=7)
        end_date = not_usd_trades['Date'].max() + pd.Timedelta(days=1)
        exchange_rate = yf.download(exchange_currencys, start=start_date, end=end_date)['Close'] 

        not_usd_trades = not_usd_trades.join(exchange_rate, on='Date')
        for currency in not_usd_trades['Price Currency'].unique():
            rows = not_usd_trades['Price Currency'] == currency
            not_usd_trades.loc[rows, 'Price'] = not_usd_trades.loc[rows, 'Price'] / not_usd_trades.loc[rows, STANDARD_CURRENCY + currency + '=X']

        not_usd_trades = not_usd_trades.drop(columns=exchange_rate.columns)
        not_usd_trades['Price Currency'] = 'USD'
        not_usd_trades['Symbol'] = not_usd_trades['Symbol'] + not_usd_trades['Original Currency'].map(YAHOO_SUFFIX)

        transactions.update(not_usd_trades)
    
    return transactions

def prepare_transactions(df):
    df['Date'] = pd.to_datetime(df['Date'])
    df['Commission'] = pd.to_numeric(df['Commission'], errors='coerce').fillna(0)
    df['Trade_Value_USD'] = df['Quantity'] * df['Price']
    fx_row = df['Trade_Value_USD'] / -df['Gross Amount '] 
    df['Commission_USD'] = df['Commission'] * fx_row 
    df['Cash_Flow_USD'] = df['Trade_Value_USD'] - df['Commission_USD'] 
    
    return df.groupby(['Date', 'Symbol']).agg({
        'Quantity': 'sum',
        'Gross Amount ': 'sum',
        'Commission': 'sum',
        'Commission_USD': 'sum',
        'Cash_Flow_USD': 'sum',
        'Original Currency': 'first'}).sort_values('Date').reset_index()

def load_stocks(ticker_currency, first_trade, years=3):
    """Download daily close prices (converted to USD) and stock splits in one request.
    ticker_currency: Series with the Yahoo ticker as index and its trading currency as value.
    Prices of non-USD tickers are divided by the daily USD<currency> rate, so every column
    is in USD. The exchange rate columns are removed again before returning.
    """
    fx_tickers = [STANDARD_CURRENCY + c + '=X' for c in ticker_currency.unique() if c != STANDARD_CURRENCY]
    tickers_list = ticker_currency.index.tolist() + [SYMBOL] + fx_tickers

    start = min(first_trade, pd.Timestamp.today() - pd.DateOffset(years=years))
    data = yf.download(tickers_list, start=start, actions=True)

    prices = data['Close']
    splits = data['Stock Splits'].replace(0, 1).fillna(1)   

    fx = prices[fx_tickers].ffill()                          
    for ticker, currency in ticker_currency.items():
        if currency != STANDARD_CURRENCY:
            prices[ticker] = prices[ticker] / fx[STANDARD_CURRENCY + currency + '=X']

    return prices.drop(columns=fx_tickers), splits.drop(columns=fx_tickers)

def adjust_for_splits(transactions, splits):
    factor = transactions.apply(lambda row: splits.loc[splits.index > row['Date'], row['Symbol']].prod(), axis=1)
    transactions['Quantity'] = transactions['Quantity'] * factor

    return transactions