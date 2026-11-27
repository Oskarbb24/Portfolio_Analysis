import numpy as np
import pandas as pd


STEPS_PER_DAY = {'d':1, 'h':24, 'm':24*60}

def create_gbm_paths(df_daily_returns, mu:float, T:float, n_paths:int, unit:str, seed=None):
    
    if unit not in STEPS_PER_DAY:
        raise ValueError(f'Unknown unit {unit}. Allowed: {list(STEPS_PER_DAY)} ')

    days = T * 252
    n_steps = int(round(days * STEPS_PER_DAY[unit]))
    
    if seed is not None:
        np.random.seed(seed)
    
    dt = T / n_steps
    sigma = df_daily_returns['Daily_returns'].std() * np.sqrt(252)
   
    Z = np.random.standard_normal((n_paths, n_steps))
    
    increments = (mu - sigma ** 2 / 2) * dt + sigma * np.sqrt(dt) * Z   
    log_paths = np.cumsum(increments, axis=1)
    S = 100 * np.exp(np.hstack([np.zeros((n_paths, 1)), log_paths]))     

    return S

def evaluate_gmb(S):
    running_max = np.maximum.accumulate(S, axis=1)
    drawdowns = (S / running_max) - 1
    max_drawdowns = drawdowns.min(axis=1)
    avg_max_drawdowns = max_drawdowns.mean()

    dar_95 = np.percentile(max_drawdowns, 5)
    cdar_95 = max_drawdowns[max_drawdowns <= dar_95].mean()

    print()
    print('Results Monte Carlo Simulation')
    print(f'Average Max Drawdown: {avg_max_drawdowns:,.2f}')
    print(f'Drawdown at Risk (95%): {dar_95:,.2f}')
    print(f'Conditional Drawdown at Risk (95%): {cdar_95:,.2f}')

