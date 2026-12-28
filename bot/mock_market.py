"""Dry run of strategy.py against a fake market, so that no order leaves this computer.

The clock is fake too, so a full trading day takes a few minutes.

    python3 mock_market.py                      a made-up day (random walks that jump back home now and then)
    python3 mock_market.py --tape tape.csv      a recorded day (columns time, symbol, bid, ask, mid)
    python3 mock_market.py --no-jumps           a made-up day in which prices never jump home
    python3 mock_market.py --restart            stops the bot half way and starts it again

The made-up prices are there to check that the code works. The profit on them says nothing about the strategy,
because the jumps home are built in.
"""
import argparse
import contextlib
import datetime as dt
import io
import os
import shutil
import sys
import tempfile
import time
import types
from math import erf, exp, log, sqrt

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
IV = {'SPY': 0.20, 'AAPL': 0.28, 'MSFT': 0.24, 'NVDA': 0.30}
HOME = {'SPY': 680, 'QQQ': 610, 'IWM': 250, 'EEM': 54, 'XLE': 45, 'XLF': 54, 'GLD': 395, 'TLT': 88, 'HYG': 80,
        'USO': 68, 'AAPL': 269, 'MSFT': 514, 'NVDA': 203, 'AMZN': 230, 'META': 650, 'GOOGL': 305, 'TSLA': 470,
        'JPM': 315}
START_CASH = 1_000_000.0
rng = np.random.default_rng(2)


# ---------- prices ----------
def made_up_day(day, jumps=True):
    """Every 5 seconds: a random walk around home that goes back to home about every 45 minutes, plus quote noise."""
    index = pd.date_range(f'{day} 08:55', f'{day} 17:10', freq='5s', tz='UTC')
    prices = {}
    for symbol, home in HOME.items():
        steps = 0.0025 * rng.standard_normal(len(index))
        jump = rng.random(len(index)) < (1 / 540 if jumps else 0)
        distance, path = 0.0, np.empty(len(index))
        for i, step in enumerate(steps):
            distance = 0.005 * rng.standard_normal() if jump[i] else distance + step
            path[i] = distance
        prices[symbol] = home * np.exp(path + 0.0005 * rng.standard_normal(len(index)))
    return pd.DataFrame(prices, index=index)


def recorded_day(path):
    tape = pd.read_csv(path, low_memory=False)
    tape['time'] = pd.to_datetime(tape.time, utc=True, format='ISO8601', errors='coerce')
    tape['mid'] = pd.to_numeric(tape.mid, errors='coerce')
    tape = tape.dropna(subset=['time', 'mid'])
    return tape.pivot_table(index='time', columns='symbol', values='mid').sort_index().ffill().bfill()


# ---------- clock ----------
class Clock:
    now = None


class FakeDatetime(dt.datetime):
    @classmethod
    def now(cls, tz=None):
        return Clock.now.astimezone(tz) if tz else Clock.now.replace(tzinfo=None)


def fake_sleep(seconds):
    Clock.now += dt.timedelta(seconds=seconds + 0.4)       # 0.4 s for the requests themselves


# ---------- the exchange ----------
def black_scholes(spot, strike, years, vol, kind, rate=0.04):
    cdf = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
    d1 = (log(spot / strike) + (rate + 0.5 * vol * vol) * years) / (vol * sqrt(years))
    d2 = d1 - vol * sqrt(years)
    call = spot * cdf(d1) - strike * exp(-rate * years) * cdf(d2)
    return call if kind == 'C' else call - spot + strike * exp(-rate * years)


class Market:
    """Fills market orders at the quote. One in 20 option sales is rejected, as happened in the competition."""

    def __init__(self, prices):
        self.prices = prices
        self.cash, self.positions = START_CASH, {}
        self.expiry = prices.index[0].normalize() + pd.Timedelta(days=7, hours=21)
        self.orders = {'stock': 0, 'option': 0, 'rejected': 0}

    def spot(self, symbol):
        i = self.prices.index.searchsorted(pd.Timestamp(Clock.now), side='right') - 1
        return float(self.prices[symbol].iloc[max(i, 0)]) * (1 + 2e-5 * rng.standard_normal())

    def option(self, symbol):
        stock, _, kind, strike = symbol.split('_')
        years = (self.expiry - Clock.now).total_seconds() / 86400 / 365
        return max(black_scholes(self.spot(stock), float(strike), years, IV[stock], kind), 0.0)

    def get_tape(self):
        quotes = {}
        for symbol in self.prices.columns:
            mid = self.spot(symbol)
            quotes[symbol] = {'bid': mid * 0.9999, 'ask': mid * 1.0001, 'mid': mid}
        return quotes

    def get_account(self):
        equity = self.cash
        for symbol, p in self.positions.items():
            if p['qty']:
                equity += p['qty'] * (self.option(symbol) * 100 if symbol.count('_') == 3 else self.spot(symbol))
        return {'cash': self.cash, 'equity': equity, 'positions': {s: dict(p) for s, p in self.positions.items()}}

    def list_options(self, stock):
        expiry, spot = self.expiry.strftime('%Y-%m-%d'), self.spot(stock)
        rows = [{'symbol': f'{stock}_{expiry}_{kind}_{round(spot * k)}', 'underlying': stock, 'expiry': expiry,
                 'cp': kind, 'strike': float(round(spot * k))} for k in np.arange(0.70, 1.31, 0.01) for kind in 'CP']
        return pd.DataFrame(rows).drop_duplicates('symbol').sort_values(['cp', 'strike']).reset_index(drop=True)

    def options_quote(self, symbol):
        mid = self.option(symbol)
        return {'bid': max(mid - 0.01, 0.0), 'ask': mid + 0.01, 'mid': mid, 'iv': IV[symbol.split('_')[0]]}

    def order(self, symbol, qty):
        """qty is positive to buy and negative to sell."""
        side = 1 if qty > 0 else -1
        if symbol.count('_') == 3:
            self.orders['option'] += 1
            if side < 0 and rng.random() < 0.05:
                self.orders['rejected'] += 1
                return {'status': 'rejected', 'reason': 'stale_market'}
            price, commission, size = max(self.option(symbol) + 0.01 * side, 0.0), 0.0, 100
        else:
            self.orders['stock'] += 1
            price = self.spot(symbol) * (1 + 1e-4 * side)
            commission, size = 1e-4 * price * abs(qty), 1
        p = self.positions.setdefault(symbol, {'qty': 0.0, 'avg_cost': 0.0})
        new = p['qty'] + qty
        if side > 0 and new:
            p['avg_cost'] = (p['avg_cost'] * p['qty'] + price * qty) / new if p['qty'] > 0 else price
        p['qty'] = new
        self.cash -= qty * price * size + commission
        return {'status': 'filled', 'symbol': symbol, 'price': price, 'qty': abs(qty), 'commission': commission}

    def module(self):
        """The same functions the bot imports from exchange."""
        m = types.ModuleType('exchange')
        m.get_tape, m.get_account = self.get_tape, self.get_account
        m.list_options, m.options_quote = self.list_options, self.options_quote
        m.buy = m.buy_option_symbol = lambda symbol, qty: self.order(symbol, float(qty))
        m.sell = m.sell_option_symbol = lambda symbol, qty: self.order(symbol, -float(qty))
        return m


# ---------- the dry run ----------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tape', help='CSV with the recorded prices of one day')
    ap.add_argument('--no-jumps', action='store_true')
    ap.add_argument('--restart', action='store_true')
    args = ap.parse_args()

    prices = recorded_day(args.tape) if args.tape else made_up_day('2026-12-23', jumps=not args.no_jumps)
    market = Market(prices)
    Clock.now = dt.datetime.combine(prices.index[len(prices) // 2].date(), dt.time(8, 59), dt.timezone.utc)
    sys.modules['exchange'] = market.module()
    os.environ['BOT_FOLDER'] = folder = tempfile.mkdtemp(prefix='bot_')
    os.environ['NTFY_TOPIC'] = ''                           # no phone messages in a dry run

    source = open(os.path.join(HERE, 'strategy.py')).read()
    clock_import, end = 'from datetime import datetime, timezone', "END_AT     = '18:00'"
    assert clock_import in source and end in source
    source = source.replace(clock_import, 'from datetime import timezone')
    runs = [source.replace(end, "END_AT     = '14:30'"), source] if args.restart else [source]

    real_sleep, time.sleep = time.sleep, fake_sleep
    try:
        for n, code in enumerate(runs, 1):
            log_text, names = io.StringIO(), {'datetime': FakeDatetime, '__name__': '__main__'}
            with contextlib.redirect_stdout(log_text):
                exec(compile(code, 'strategy.py', 'exec'), names)
            lines = log_text.getvalue().splitlines()
            print(f'Run {n}, alerts and errors')
            print('\n'.join('  ' + x for x in lines if 'ALERT' in x or 'error' in x) or '  none')
            print('Last minutes')
            print('\n'.join('  ' + x for x in [x for x in lines if '| PnL today' in x][-3:]))
    finally:
        time.sleep = real_sleep
        shutil.rmtree(folder)

    account = market.get_account()
    left = {s: p['qty'] for s, p in account['positions'].items() if abs(p['qty']) > 1e-9}
    print('Orders', market.orders)
    print('Still open at the end', left or 'nothing')
    print('PnL', round(account['equity'] - START_CASH))


if __name__ == '__main__':
    main()
