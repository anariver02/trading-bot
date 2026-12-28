"""Trading bot for the Career26 Quant Trading Academy competition (simulated market, December 2026).

One loop asks for prices every 5 seconds and takes its decisions once a minute, on the median price of the
minute that has just ended. Single quotes are noisy and the median is not.

Three strategies run side by side, each with its own profit and loss and its own stop:

  S2  Mean reversion on 18 stocks and ETFs. Measures how far each price is from its 30-minute average, in units of
      its own volatility, and bets on the way back. Longs and shorts roughly cancel.
  S3  Long straddles on SPY, AAPL, MSFT and NVDA. Options were quoted at 20-30% implied volatility while prices
      moved far more, so the bot holds one at-the-money call and put per stock. When the pair is worth twice its
      cost, it is sold and a new one is bought at the current price.
  S4  Snap-back options on the same four stocks. Each price jumped back to a stable "home" level several times a
      day. When a stock is more than 4% from home, the bot buys one cheap option that pays if it returns.

S1, on currencies, was dropped on the first day of trading because costs were larger than its edge.

The names used below: "anchor" is the home level S4 is using now, a "snap" is a jump of more than 6% in a minute, and
"dust" is an option whose bid is under 5 cents, which is kept because it can recover its value.

The bot can be stopped and started again at any time. It rebuilds the day from its own CSV files.
All clock times in this file are Madrid time (one hour ahead of the UK).
"""
import csv
import json
import os
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

# The functions that talk to the market. mock_market.py provides them for a dry run; in the competition
# they came from the academy's notebook, which is not included here.
from exchange import (buy, buy_option_symbol, get_account, get_tape, list_options, options_quote, sell,
                      sell_option_symbol)

MADRID = ZoneInfo('Europe/Madrid')
today  = datetime.now(MADRID).strftime('%Y-%m-%d')
FOLDER = os.environ.get('BOT_FOLDER', 'bot_logs')   # where the CSV files go
os.makedirs(FOLDER, exist_ok=True)
TAPE_FILE   = f'{FOLDER}/tape_{today}.csv'          # every price we see (one file per day)
TRADES_FILE = f'{FOLDER}/trades_{today}.csv'        # every order we send
START_FILE  = f'{FOLDER}/start_equity_{today}.txt'  # equity at the first start of the day
EQUITY_FILE = f'{FOLDER}/equity_{today}.csv'        # equity every minute (for Sharpe and drawdown)
S3_FILE     = f'{FOLDER}/s3_{today}.csv'            # S3 cash, option value and PnL every minute
DUST_FILE   = f'{FOLDER}/s3_dust_{today}.json'      # worthless leftover legs (bid ~0) we stop tracking

# ---------- S2 RULES ----------
SYMBOLS    = ['SPY','QQQ','IWM','EEM','XLE','XLF','GLD','TLT','HYG','USO',
              'AAPL','MSFT','NVDA','AMZN','META','GOOGL','TSLA','JPM']
UNIT_USD   = 10_000      # 1 unit = $10k per stock -> max $180k gross, net about 0 (market-neutral)
MEAN_MIN   = 30          # z-score: distance from the 30-minute average of minute medians...
VOL_MIN    = 30          # ...measured in 30-minute volatility units
Z_ENTRY    = 1.0         # |z| < 1 -> no position (just noise)
MIN_TRADE  = 0.10        # only trade if the change is > 10% of a unit
HEDGE      = True        # market-neutral: longs and shorts in dollars roughly cancel, so a crash
                         # of the whole market barely moves us (net exposure max ~$8k instead of ~$49k)
KILL_USD   = -10_000     # floor for the day, about 3 times a normal dip
TRAIL_USD  = 10_000      # trailing stop: S2 off if its PnL falls 10k below its best of the day
STOP_AT    = '17:50'     # close everything, no overnight risk
END_AT     = '18:00'     # the loop stops
POLL_S     = 5           # ask for prices every 5 s (same results as 1 s in tests, with less load on the server)
ALERT_TOPIC = os.environ.get('NTFY_TOPIC', '')   # phone alerts through the ntfy app ('' = off)
MINUTE_TOPIC = ALERT_TOPIC + '-min' if ALERT_TOPIC else ''   # silent status line every few minutes

# ---------- ALARMS (each one prints 'ALERT' and, if set, sends it to the phone) ----------
MAX_COST_BP = 25         # average cost per fill above 25 bp (after 40 fills) -> go flat for the day
MIN_FILLS   = 40         # single fills are noisy (+-50 bp), so judge costs on 40+ fills
SHOCK_SIGMA = 1e9        # off: for stocks, shocks are what we trade (they tend to come back)
FROZEN_MIN  = 5          # price identical for 5 minutes -> feed frozen, don't trade that symbol
NO_DATA_MIN = 5          # no prices from the server for 5 minutes -> alert (positions are still open)
# ---------- S3 AND S4 RULES ----------
OPT_UNDERLYINGS = ['SPY', 'AAPL', 'MSFT', 'NVDA']   # the stocks that have options
CONTRACTS  = 3           # per leg, 1 contract = 100 shares
TP_X       = 2.0         # take profit when the straddle is worth 2x its cost (1.5x, 2x and 3x were all positive in replay)
S3_FLOOR   = -15_000     # S3 off for the day below this PnL
S3_TRAIL   = 30_000      # S3 off if its PnL falls 30k below its best of the day (trailing stop)
DUST_BID   = 0.05        # a leg whose bid is below 5 cents is worth ~nothing: keep it, it can recover
OPT_COOL_MIN = 10        # an option order rejected (e.g. halted) -> leave that underlying alone 10 min
GLOBAL_FLOOR = -15_000   # whole account down 15k on the day -> everything flat
S4_FILE     = f'{FOLDER}/s4_{today}.csv'            # S4 cash, option value and PnL every minute
S4_OPEN_FILE = f'{FOLDER}/s4_open_{today}.json'    # which option symbols belong to S4 (so S3 leaves them alone)
S4_CONTRACTS = 3         # options per bet
S4_ENTRY   = 0.04        # stock more than 4% away from its anchor -> buy the option that pays on the way back
S4_STRIKE  = 0.05        # strike 5% from the current price, towards the anchor (cheap, still pays at the snap back)
S4_EXIT    = 0.015       # back within 1.5% of the anchor -> the snap back happened, sell
SNAP_JUMP  = 0.03        # median 1-minute move of the 4 option stocks above 3% = a snap back
S4_FLOOR   = -15_000     # S4's own stop: PnL below -15k, or 30k below its best -> S4 flat for the day
S4_TRAIL   = 30_000
S4_FRACTION = None       # None = fixed size (S4_CONTRACTS). 0.005 = 0.5% of equity per bet, used only in the last
                         # half hour of 23 December
S4_MAX_QTY  = 2_000      # never more than 2,000 contracts in one order
IV_NORMAL  = {'SPY': 0.20, 'AAPL': 0.28, 'MSFT': 0.24, 'NVDA': 0.30}   # IV quoted on 18 December, the same for all strikes
IV_MAX_X   = 1.5          # IV guard: no new option buys when IV > 1.5x normal
NO_SNAP_MIN = 150        # regime detector: no snap in ANY of the 4 stocks for 150 min -> S2 flat, S4 paused
SNAP_JUMP_U = 0.06       # one stock's 1-minute median move above 6% = a snap for THAT stock
HOME_PRIOR = {'SPY': 680.0, 'AAPL': 269.0, 'MSFT': 514.0, 'NVDA': 203.0}   # home levels of 15-21 December
HOME_TOL   = 0.05        # a new anchor is accepted only within 5% of HOME_PRIOR
STEP_UP2_CONTRACTS = 10  # second step-up (None = stop at 5). Needs the day at +150k, a snap seen, no alarm
STEP_UP2_CUSHION = 150_000
DAY_TRAIL_PER_CONTRACT = 15_000   # day profit lock = 15k x contracts below the day's best PnL -> all flat
MINUTE_EVERY = 5         # phone status every 5 minutes (ntfy free plan limit)
STEP_UP_CONTRACTS = 5    # option size step-up (None = stay at CONTRACTS all day). Starts at 3 contracts; goes to 5 by
STEP_UP_CUSHION = 20_000 # itself once the day is up 20k, a snap back was seen and no alarm is on (no restart needed).
                         # Why a cushion: a normal dip at 5 contracts (~5 x 2.4k) plus S2's (~5k) could reach the
                         # -15k global floor on a flat morning and switch everything off for nothing.

# no S2 trading around central bank announcements
PAUSES = {'2026-12-17': {s: [('12:55', '13:15'), ('14:10', '14:55')] for s in SYMBOLS},   # Bank of England at 13:00, ECB at 14:15
          '2026-12-18': {}}

# ---------- helper functions ----------
def alert(msg, phone=True):        # print an alarm and (optionally) send it to your phone
    print('ALERT', hhmm(datetime.now(timezone.utc)), msg)
    if ALERT_TOPIC and phone:
        try: requests.post(f'https://ntfy.sh/{ALERT_TOPIC}', data=msg.encode(), timeout=5)
        except Exception: pass

def hhmm(t):                       # '13:05' style text for a time, in Madrid
    return t.astimezone(MADRID).strftime('%H:%M')

def in_pause(sym, t):              # True if this symbol is inside a pause window now
    now = hhmm(t)
    return any(a <= now < b for a, b in PAUSES.get(today, {}).get(sym, []))

def append_rows(path, header, rows):   # add rows to a CSV, header only the first time
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if new: w.writerow(header)
        w.writerows(rows)

def target_units(closes):          # THE STRATEGY. closes = list of 1-minute closes
    if len(closes) < VOL_MIN + 1:
        return 0.0                 # warm-up: not enough history yet
    lp   = np.log(np.array(closes))
    rets = np.diff(lp)[-VOL_MIN:]                 # last 30 one-minute returns
    vol  = rets.std()
    if vol == 0:
        return 0.0
    z = (lp[-1] - lp[-MEAN_MIN:].mean()) / vol    # how stretched is the price?
    if abs(z) < Z_ENTRY:
        return 0.0                                # normal noise -> stay flat
    return float(np.clip(-z / 2, -1, 1))          # bet against the stretch, max 1 unit

def load_cost_log():               # stock fill costs so far today, so a restart keeps the cost check on the whole day
    try:
        t = pd.read_csv(TRADES_FILE, usecols=['symbol', 'cost_bp'])
        t = t[~t.symbol.astype(str).str.contains('_')]          # stock fills only (options are logged apart)
        return [float(x) for x in pd.to_numeric(t.cost_bp, errors='coerce').dropna()]
    except Exception:
        return []
cost_log = load_cost_log()         # cost of each fill in bp (commission + distance from mid)
def send(sym, qty, mid, reason, units):   # send one market order and log it
    side = 'buy' if qty > 0 else 'sell'
    try:
        resp = buy(sym, abs(qty)) if qty > 0 else sell(sym, abs(qty))
    except Exception as e:
        resp = {'error': str(e)}   # e.g. timeout: do NOT resend; next minute re-reads the account
    fill, comm = resp.get('price'), resp.get('commission')
    if not fill:
        alert(f'order not filled: {side} {sym} {abs(qty)} -> {str(resp)[:100]}')
    cost_bp = None
    if fill and comm is not None:
        slip = (fill - mid) / mid * (1 if qty > 0 else -1)      # paid above mid (buy) / below mid (sell)
        cost_bp = round((slip + comm / (abs(qty) * fill)) * 1e4, 2)
        cost_log.append(cost_bp)
    append_rows(TRADES_FILE, ['time','symbol','side','qty','mid_before','fill','commission','cost_bp','reason','units','response'],
                [[datetime.now(timezone.utc).isoformat(), sym, side, abs(qty), mid,
                  fill, comm, cost_bp, reason, units, str(resp)[:200]]])
    print(hhmm(datetime.now(timezone.utc)), side, sym, abs(qty), '| cost bp', cost_bp, '|', str(resp)[:120])

def account():                     # equity and what we really hold, straight from the server
    acct = get_account()
    return acct['equity'], {s: p['qty'] for s, p in acct['positions'].items()}

def load_today_closes():           # rebuild 1-minute closes from today's file (after a restart)
    closes = {s: [] for s in SYMBOLS}
    if os.path.exists(TAPE_FILE):
        d = pd.read_csv(TAPE_FILE, usecols=['time', 'symbol', 'mid'])
        d = d[d.symbol.isin(SYMBOLS)]
        d['time'] = pd.to_datetime(d.time, utc=True, errors='coerce', format='ISO8601')
        d['mid'] = pd.to_numeric(d.mid, errors='coerce')
        d = d.dropna(subset=['time', 'mid'])          # skip broken lines (e.g. cut off by a restart)
        if (datetime.now(timezone.utc) - d.time.max()).total_seconds() > 300:
            return closes          # file is more than 5 min old (gap) -> start fresh with a clean warm-up
        t = d.time.drop_duplicates().sort_values()
        jumps = t[t.diff() > pd.Timedelta(minutes=5)]
        if len(jumps):
            d = d[d.time >= jumps.iloc[-1]]   # keep only prices AFTER the last gap (older ones are stale)
        spy = d[d.symbol == 'SPY'].sort_values('time')
        moved = spy[spy.mid.diff().fillna(1) != 0].time  # times when SPY's price actually changed
        stale = moved[moved.diff() > pd.Timedelta(minutes=5)]
        if len(stale):
            d = d[d.time >= stale.iloc[-1]]   # a freeze longer than 5 min counts as a gap too
        m = d.pivot_table(index='time', columns='symbol', values='mid').resample('1min').median()
        for s in SYMBOLS:
            if s in m: closes[s] = m[s].dropna().tolist()[:-1]   # drop the unfinished minute
    return closes

# ---------- S3 helpers ----------
dust = set(json.load(open(DUST_FILE))) if os.path.exists(DUST_FILE) else set()
def save_dust():
    json.dump(sorted(dust), open(DUST_FILE, 'w'))

def legs_held(raw, u):             # option legs of underlying u that we hold now (leftover dust excluded)
    return {s: p for s, p in raw.items() if s.startswith(u + '_') and p.get('qty', 0) > 0 and s not in dust and s not in s4_open and s not in s4_dust}

def send_opt(sym, side, qty, reason):   # one option order, logged in the same trades file
    try:                                   # the option's quote just before the order (to compare the fill with the quote)
        mid = float(options_quote(sym)['mid'])
    except Exception:
        mid = None
    try:
        resp = buy_option_symbol(sym, qty) if side == 'buy' else sell_option_symbol(sym, qty)
    except Exception as e:
        resp = {'error': str(e)}
    global last_opt_resp; last_opt_resp = resp   # S4 reads it to decide whether to retry smaller
    fill, comm = resp.get('price'), resp.get('commission')
    ok = resp.get('status') == 'filled' and fill is not None
    slip_bp = round((fill - mid) / mid * (1 if side == 'buy' else -1) * 1e4, 1) if (ok and mid) else None
    append_rows(TRADES_FILE, ['time','symbol','side','qty','mid_before','fill','commission','cost_bp','reason','units','response'],
                [[datetime.now(timezone.utc).isoformat(), sym, side, qty, mid, fill, comm, slip_bp, reason, None, str(resp)[:200]]])
    print(hhmm(datetime.now(timezone.utc)), reason[:2].upper(), side, sym, qty, '|', str(resp)[:110])
    cash = 0.0
    if ok:
        cash = (-1 if side == 'buy' else 1) * fill * qty * 100 - (comm or 0)
    return ok, cash

def s3_cash_from_file(prefix='s3'):   # S3 (or S4) cash flows so far today (so a restart keeps the PnL right)
    if not os.path.exists(TRADES_FILE): return 0.0
    try:
        d = pd.read_csv(TRADES_FILE, usecols=['side','qty','fill','commission','reason'])
    except Exception:
        return 0.0
    d = d[d.reason.astype(str).str.startswith(prefix)]
    d['fill'] = pd.to_numeric(d.fill, errors='coerce'); d['qty'] = pd.to_numeric(d.qty, errors='coerce')
    d['commission'] = pd.to_numeric(d.commission, errors='coerce').fillna(0)
    d = d.dropna(subset=['fill', 'qty'])
    sign = np.where(d.side == 'buy', -1, 1)
    return float((sign * d.fill * d.qty * 100 - d.commission).sum())

def s3_mark(raw):                  # value (at the bid) and cost of the straddle we hold, per underlying
    marks, all_ok = {}, True
    for u in OPT_UNDERLYINGS:
        held, val, cost, bids, ok_u = legs_held(raw, u), 0.0, 0.0, {}, True
        for s, p in held.items():
            try:
                bids[s] = float(options_quote(s)['bid'])
                val += bids[s] * p['qty']
            except Exception:
                ok_u = all_ok = False
            cost += float(p['avg_cost']) * p['qty']
        marks[u] = (held, val, cost, bids, ok_u)
    dust_val, dust_bids = 0.0, {}
    for s in dust:                 # leftover legs: still counted in S3's value (they can come back to life)
        p = raw.get(s)
        if not p or p.get('qty', 0) <= 0: continue
        try:
            dust_bids[s] = float(options_quote(s)['bid']); dust_val += dust_bids[s] * p['qty']
        except Exception:
            all_ok = False
    marks['_dust'] = (dust_val, dust_bids)
    return marks, all_ok

iv_warned = set()
def iv_ok(u, sym):                 # IV guard: is this option priced at (roughly) the normal IV?
    try:
        iv = float(options_quote(sym).get('iv') or 0)
    except Exception:
        return False
    normal = IV_NORMAL.get(u)
    if normal and iv > IV_MAX_X * normal:
        if u not in iv_warned:
            alert(f'IV GUARD: {u} IV {iv:.0%} vs normal {normal:.0%} -> no new {u} option buys (holdings kept)')
            iv_warned.add(u)
        return False
    if u in iv_warned:
        alert(f'IV GUARD: {u} IV back to {iv:.0%} -> buying {u} options again'); iv_warned.discard(u)
    return True

def buy_straddle(u, spot):         # buy 1 at-the-money call + put on the nearest expiry at least 2 days away
    ch = list_options(u)
    soon = (datetime.now(MADRID) + pd.Timedelta(days=2)).strftime('%Y-%m-%d')
    exps = sorted(e for e in ch.expiry.unique() if e >= soon)
    if not exps: return False, 0.0
    c = ch[(ch.expiry == exps[0]) & (ch.cp == 'C')]
    k = c.iloc[(c.strike - spot).abs().argsort().iloc[0]].strike
    legs = list(ch[(ch.expiry == exps[0]) & (ch.strike == k)].symbol)
    if not legs or not iv_ok(u, legs[0]): return False, 0.0
    if any(s in dust for s in legs):           # (rare) same symbol as a leftover: track it again
        dust.difference_update(legs); save_dust()
    cash, all_ok = 0.0, True
    for s in legs:
        ok, cf = send_opt(s, 'buy', CONTRACTS, 's3_buy')
        cash += cf; all_ok = all_ok and ok
    return all_ok, cash

# ---------- S4 helpers ----------
_s4 = json.load(open(S4_OPEN_FILE)) if os.path.exists(S4_OPEN_FILE) else {'open': [], 'dust': []}
s4_open, s4_dust = set(_s4['open']), set(_s4['dust'])
def save_s4():
    json.dump({'open': sorted(s4_open), 'dust': sorted(s4_dust)}, open(S4_OPEN_FILE, 'w'))

last_snap_k = None                 # index (in minutes of history) of the latest snap back in ANY stock
def find_anchor(hist):             # hist = list of {stock: minute median}; returns {stock: anchor} (per stock)
    global last_snap_k
    U = OPT_UNDERLYINGS
    anchor = dict(HOME_PRIOR)                          # start from the known home levels
    last_u = {u: -99 for u in U}; last_all = -99
    for k in range(1, len(hist)):
        try:
            mv = {u: abs(np.log(hist[k][u] / hist[k-1][u])) for u in U}
        except Exception:
            continue
        if k >= 2:                 # a snap that falls mid-minute shows as two smaller moves -> also look over 2 minutes
            try:
                if max(abs(np.log(hist[k][u] / hist[k-2][u])) for u in U) > SNAP_JUMP_U:
                    last_snap_k = max(last_snap_k or 0, k)      # counts for the regime detector only (anchors unchanged)
            except Exception:
                pass
        if float(np.median(list(mv.values()))) > SNAP_JUMP and k - last_all >= 5:   # all 4 stocks together
            last_all = k; last_snap_k = k
        for u in U:
            if mv[u] > SNAP_JUMP_U and k - last_u[u] >= 5:   # this stock snapped
                last_u[u] = k; last_snap_k = max(last_snap_k or 0, k)
                if k + 3 < len(hist):                  # wait 3 minutes, then the median of those 3 = its anchor
                    a = float(np.median([hist[j][u] for j in range(k+1, k+4)]))
                    if abs(a / HOME_PRIOR[u] - 1) < HOME_TOL:   # only if it landed near home
                        anchor[u] = a
    return anchor

def buy_s4(u, spot, anchor_u):     # buy 1 option that pays if u goes back to its anchor
    cp = 'P' if spot > anchor_u else 'C'
    target = spot * (1 - S4_STRIKE if cp == 'P' else 1 + S4_STRIKE)
    ch = list_options(u)
    soon = (datetime.now(MADRID) + pd.Timedelta(days=2)).strftime('%Y-%m-%d')
    exps = sorted(e for e in ch.expiry.unique() if e >= soon)
    if not exps: return False, 0.0
    c = ch[(ch.expiry == exps[0]) & (ch.cp == cp)]
    sym = c.iloc[(c.strike - target).abs().argsort().iloc[0]].symbol
    if not iv_ok(u, sym): return False, 0.0
    qty = S4_CONTRACTS
    if S4_FRACTION:                # 0.5% of equity per bet
        try:
            ask = float(options_quote(sym)['ask'])
            if ask > 0:
                qty = int(min(S4_MAX_QTY, max(S4_CONTRACTS, S4_FRACTION * equity // (ask * 100))))
        except Exception:
            qty = S4_CONTRACTS
    ok, cf = send_opt(sym, 'buy', qty, 's4_buy')
    if not ok and qty > S4_CONTRACTS:
        why = str(last_opt_resp)
        if 'rejected' in why and 'halt' not in why and 'stale' not in why:   # maybe too big for the server
            alert(f'S4 {u}: order for {qty} contracts rejected -> trying the normal size {S4_CONTRACTS}')
            ok, cf = send_opt(sym, 'buy', S4_CONTRACTS, 's4_buy')
    if ok:
        s4_open.add(sym); s4_dust.discard(sym); save_s4()
    return ok, cf

def load_day_peak():                # best PnL of the day so far (survives restarts), for the day profit lock
    try:
        return float(pd.read_csv(EQUITY_FILE, usecols=['pnl_today'])['pnl_today'].max())
    except Exception:
        return 0.0

# ---------- start-up ----------
while True:                        # wait for the server (404/504 before the open is normal)
    try:
        equity, pos0 = account(); break
    except Exception as e:
        print(hhmm(datetime.now(timezone.utc)), 'server not ready, retrying in 30 s:', e)
        time.sleep(30)
if os.path.exists(START_FILE):
    start_equity = float(open(START_FILE).read())
else:
    start_equity = equity
    open(START_FILE, 'w').write(str(equity))
    # first start of the day -> any option still held is a leftover from an earlier day (a worthless leg
    # that was kept). Park it in S3's dust list, otherwise S3 would think it is today's straddle on that stock and
    # never buy a new one. It still counts in S3's value and is sold at 17:50 if it has a bid again.
    old = [s for s, q in pos0.items() if s.count('_') == 3 and q > 0]
    if old:
        dust.update(old); save_dust()
        print('Leftover options from an earlier day (parked as dust):', old)
closes   = load_today_closes()
ticks    = {s: [] for s in SYMBOLS}   # quotes seen during the current minute
last_min = None
killed   = False
peak_pnl = -1e18                     # best S2 PnL seen since this start (for the S2 trailing kill)
s3_cash  = s3_cash_from_file()       # S3 money spent (-) and received (+) today
s3_value = 0.0                       # what the straddles we hold are worth now (at the bid)
s3_peak  = -1e18
s3_killed = False
all_off  = False
s3_trips = 0
opt_cool = {u: None for u in OPT_UNDERLYINGS}
s4_cash  = s3_cash_from_file('s4')   # S4 money spent (-) and received (+) today
s4_value = 0.0
s4_at_risk = 0.0                   # S4 stakes open now, at cost
s4_real_peak = 0.0                 # best PnL of S4's closed bets since the start
last_opt_resp = {}
s4_peak  = -1e18
s4_killed = False
s4_trades = 0
s4_cool  = {u: None for u in OPT_UNDERLYINGS}
_n = min(len(closes[u]) for u in OPT_UNDERLYINGS)     # minute medians of the 4 option stocks (for S4's anchors)
anch_hist = [{u: closes[u][len(closes[u]) - _n + i] for u in OPT_UNDERLYINGS} for i in range(_n)]
anchor = find_anchor(anch_hist)
regime_off = False
stepped  = False
stepped2 = False
day_peak = load_day_peak()
cost_stop = False
cooldown = {s: None for s in SYMBOLS}   # time until which a symbol stays flat after a shock
frozen_warned = set()
last_ok  = datetime.now(timezone.utc)
no_data_warned = False
last_hour = None
wait     = POLL_S
print('Start equity today:', start_equity, '| minutes of history loaded:', {s: len(c) for s, c in closes.items()})
print('S3 cash flows so far today:', round(s3_cash, 2), '| S4 cash flows:', round(s4_cash, 2), '| S4 options held:', sorted(s4_open))
print('S4 anchor (per stock):', {u: round(v, 2) for u, v in anchor.items()}, '| day best so far:', round(day_peak))

# ---------- main loop ----------
while hhmm(datetime.now(timezone.utc)) < END_AT:
    try:
        tape = get_tape()
        now  = datetime.now(timezone.utc)
        append_rows(TAPE_FILE, ['time','symbol','bid','ask','mid'],
                    [[now.isoformat(), s, q['bid'], q['ask'], q['mid']] for s, q in tape.items()])
        wait = POLL_S
        last_ok, no_data_warned = now, False
        minute_now = now.replace(second=0, microsecond=0)
        if last_min is not None and minute_now > last_min:
            done = {s: float(np.median(v)) for s, v in ticks.items() if v}   # median of the minute just ended
            ticks = {s: [] for s in SYMBOLS}
        else:
            done = None
        for s in SYMBOLS:
            if s in tape: ticks[s].append(tape[s]['mid'])

        minute = now.replace(second=0, microsecond=0)
        if last_min is not None and minute > last_min:          # a new minute has started
            for s, v in (done or {}).items():
                closes[s].append(v)                             # minute MEDIAN = our noise-free price
            if done and all(u in done for u in OPT_UNDERLYINGS):
                anch_hist.append({u: done[u] for u in OPT_UNDERLYINGS})
                new_anchor = find_anchor(anch_hist)
                if new_anchor and new_anchor != anchor:
                    print(hhmm(now), 'S4 new anchor:', {u: round(v, 2) for u, v in new_anchor.items()})
                anchor = new_anchor
            since = len(anch_hist) - 1 - (last_snap_k if last_snap_k is not None else 0)
            new_regime_off = since > NO_SNAP_MIN
            if new_regime_off and not regime_off:
                alert(f'REGIME: no snap back for {since} min -> S2 flat and S4 paused until the next snap back')
            if regime_off and not new_regime_off:
                alert('REGIME: snap back seen again -> S2 and S4 back on')
            regime_off = new_regime_off
            acct = get_account()
            equity, raw = acct['equity'], acct['positions']
            pos = {s: p['qty'] for s, p in raw.items()}
            pnl_today = equity - start_equity
            stop_time = hhmm(now) >= STOP_AT
            marks, marks_ok = s3_mark(raw)                      # S3: value of the straddles we hold
            if marks_ok:
                s3_value = (sum(marks[u][1] for u in OPT_UNDERLYINGS) + marks['_dust'][0]) * 100
            s3_pnl = s3_cash + s3_value
            s4_bids, s4_ok = {}, True                           # S4: value of its options (at the bid)
            for s in list(s4_open | s4_dust):
                if raw.get(s, {}).get('qty', 0) <= 0:
                    s4_open.discard(s); s4_dust.discard(s); save_s4(); continue
                try: s4_bids[s] = float(options_quote(s)['bid'])
                except Exception: s4_ok = False
            if s4_ok:
                s4_value = sum(s4_bids[s] * raw[s]['qty'] for s in s4_bids) * 100
            s4_pnl = s4_cash + s4_value
            s4_at_risk = sum(float(raw[s].get('avg_cost', 0)) * raw[s]['qty'] * 100 for s in s4_open if s in raw) if S4_FRACTION else 0.0
            stocks = sum(p['qty'] * tape[s]['mid'] for s, p in raw.items() if s in tape)
            s2_pnl = acct['cash'] + stocks - start_equity - s3_cash - s4_cash   # S2's own PnL, whatever way the server values options
            if s2_pnl + s3_pnl + s4_pnl <= GLOBAL_FLOOR - s4_at_risk and not all_off:   # open S4 stakes
                all_off = killed = s3_killed = s4_killed = True
                alert(f'GLOBAL FLOOR: PnL today {round(s2_pnl + s3_pnl + s4_pnl)} -> everything flat')
            if s4_ok:
                if not iv_warned: s4_peak = max(s4_peak, s4_pnl)   # option values inflated by an IV shock don't count as a new best
                if S4_FRACTION:   # judge S4 on its CLOSED bets (open bets at cost: each can lose at most its stake)
                    s4_real = s4_cash + s4_at_risk
                    s4_real_peak = max(s4_real_peak, s4_real)
                    s4_hit = s4_real <= s4_real_peak - max(S4_TRAIL, 3 * S4_FRACTION * equity)   # ~3 lost bets in a row
                else:
                    s4_hit = s4_pnl <= max(S4_FLOOR, s4_peak - S4_TRAIL)
                if s4_hit and not s4_killed:
                    s4_killed = True
                    alert(f'S4 KILL SWITCH: S4 PnL {round(s4_pnl)} -> S4 flat until tomorrow')
            peak_pnl = max(peak_pnl, s2_pnl)
            if s2_pnl <= max(KILL_USD, peak_pnl - TRAIL_USD) and not killed:
                killed = True
                alert(f'S2 KILL SWITCH: S2 PnL {round(s2_pnl)} -> S2 flat until tomorrow')
            if marks_ok:
                if not iv_warned: s3_peak = max(s3_peak, s3_pnl)   # option values inflated by an IV shock don't count as a new best
                if s3_pnl <= max(S3_FLOOR, s3_peak - S3_TRAIL) and not s3_killed:
                    s3_killed = True
                    alert(f'S3 KILL SWITCH: S3 PnL {round(s3_pnl)} -> S3 flat until tomorrow')
            alarm = killed or s3_killed or s4_killed or all_off or cost_stop or regime_off or iv_warned
            if (STEP_UP_CONTRACTS and not stepped and not stop_time and pnl_today >= STEP_UP_CUSHION
                    and last_snap_k is not None and not alarm):
                stepped = True                                  # one way: once stepped up, the stops guard the downside
                f = STEP_UP_CONTRACTS / CONTRACTS
                CONTRACTS = S4_CONTRACTS = STEP_UP_CONTRACTS
                S3_FLOOR, S3_TRAIL, S4_FLOOR, S4_TRAIL = S3_FLOOR * f, S3_TRAIL * f, S4_FLOOR * f, S4_TRAIL * f
                alert(f'STEP-UP: day +{round(pnl_today)} -> new options at {CONTRACTS} contracts, S3/S4 stops x{f:.2f}')
            if (STEP_UP2_CONTRACTS and stepped and not stepped2 and not stop_time and pnl_today >= STEP_UP2_CUSHION
                    and last_snap_k is not None and not alarm):  # second step-up
                stepped2 = True
                f = STEP_UP2_CONTRACTS / CONTRACTS
                CONTRACTS = S4_CONTRACTS = STEP_UP2_CONTRACTS
                S3_FLOOR, S3_TRAIL, S4_FLOOR, S4_TRAIL = S3_FLOOR * f, S3_TRAIL * f, S4_FLOOR * f, S4_TRAIL * f
                alert(f'STEP-UP 2: day +{round(pnl_today)} -> new options at {CONTRACTS} contracts, S3/S4 stops x{f:.2f}')
            lock_pnl = pnl_today - (s4_value - s4_at_risk if S4_FRACTION else 0.0)   # open S4 bets counted at cost
            if not iv_warned:
                day_peak = max(day_peak, lock_pnl)              # option values inflated by an IV shock don't count
            lock_room = DAY_TRAIL_PER_CONTRACT * CONTRACTS
            if S4_FRACTION: lock_room = max(lock_room, 3 * S4_FRACTION * equity)   # at least ~3 lost S4 bets
            if day_peak - lock_pnl >= lock_room and not all_off:   # day profit lock
                all_off = killed = s3_killed = s4_killed = True
                alert(f'DAY PROFIT LOCK: PnL today {round(pnl_today)} is {round(day_peak - pnl_today)} below its best '
                      f'({round(day_peak)}) -> everything flat for the day')
            if len(cost_log) >= MIN_FILLS and np.mean(cost_log) > MAX_COST_BP and not cost_stop:
                cost_stop = True
                alert(f'COSTS TOO HIGH: avg {np.mean(cost_log):.1f} bp per fill -> flat for the day')
            hour = hhmm(now)[:2]
            if hour != last_hour:                               # hourly status to your phone
                alert(f'status {hhmm(now)}: PnL today {round(pnl_today)}, fills {len(cost_log)}', phone=last_hour is not None)
                last_hour = hour
            sig = {s: target_units(closes[s]) for s in SYMBOLS
                   if s in tape and not (len(closes[s]) >= 2 and closes[s][-1] == closes[s][-2])}
            if HEDGE and sig:                                   # remove the common (market) part of the bets
                avg = float(np.mean(list(sig.values())))
                sig = {s: float(np.clip(u - avg, -1, 1)) for s, u in sig.items()}
            for s in SYMBOLS:
                if s not in tape: continue                      # symbol suspended -> skip it
                c = closes[s]
                if not c: continue
                mid = c[-1]                                     # reference price = last minute median
                if len(c) >= 2 and c[-1] == c[-2]:              # 2 identical minute medians = feed frozen (noise never repeats)
                    if s not in frozen_warned: alert(f'{s} price frozen, history wiped -> flat + fresh warm-up once it moves'); frozen_warned.add(s)
                    closes[s] = []                              # frozen history is stale -> forget it (fresh warm-up later)
                    continue
                if len(c) >= 2: frozen_warned.discard(s)
                if len(c) > VOL_MIN + 1:                        # shock detector (price-based regime change)
                    r = np.diff(np.log(c[-(VOL_MIN + 2):]))
                    if abs(r[-1]) > SHOCK_SIGMA * r[:-1].std():
                        cooldown[s] = now + pd.Timedelta(minutes=15)
                        alert(f'SHOCK on {s}: 1-min move {r[-1]*100:.2f}% -> flat 15 min')
                in_cool = cooldown[s] is not None and now < cooldown[s]
                if killed or cost_stop or stop_time or in_pause(s, now) or in_cool or regime_off:
                    units = 0.0
                    reason = ('kill' if killed else 'costs' if cost_stop else 'stop_time' if stop_time
                              else 'pause' if in_pause(s, now) else 'regime' if regime_off else 'shock')
                else:
                    units, reason = sig.get(s, 0.0), 'signal'
                if abs(pos.get(s, 0.0)) * mid > 1.5 * UNIT_USD:
                    alert(f'{s} position too big ({round(pos[s])} = ${round(abs(pos[s])*mid)}), correcting')
                target_qty = round(units * UNIT_USD / mid)     # dollars -> whole units of the asset
                diff = target_qty - round(pos.get(s, 0.0))      # trade ONLY the difference
                if diff != 0 and (abs(diff) * mid > MIN_TRADE * UNIT_USD or target_qty == 0):
                    send(s, diff, mid, reason, round(units, 2))
            if int(hhmm(now)[3:]) % 10 == 0:                   # check every 10 min: does the server's equity include the options?
                print(hhmm(now), 'CHECK equity - cash - stocks =', round(equity - acct['cash'] - stocks),
                      '| S3 value (at bid) =', round(s3_value))
            # ---------- S3: long straddles ----------
            for u in OPT_UNDERLYINGS:
                held, val, cost, bids, ok_u = marks[u]
                try:
                    if s3_killed or stop_time:                  # S3 off -> sell whatever still has a bid
                        for s, p in held.items():
                            if bids.get(s, 1.0) >= DUST_BID:
                                ok, cf = send_opt(s, 'sell', p['qty'], 's3_stop'); s3_cash += cf
                            else:
                                dust.add(s); save_dust()
                        if u == OPT_UNDERLYINGS[-1]:             # once per minute: leftover legs with a bid again
                            for s, b in marks['_dust'][1].items():
                                if b >= DUST_BID:
                                    ok, cf = send_opt(s, 'sell', raw[s]['qty'], 's3_stop'); s3_cash += cf
                        continue
                    if opt_cool[u] is not None and now < opt_cool[u]:
                        continue
                    if held and ok_u and len(held) == 1:        # half a straddle left (one leg of a take-profit was
                        s, p = next(iter(held.items()))          # rejected, e.g. 'stale_market') -> finish selling it, then rebuy
                        if bids.get(s, 0.0) >= DUST_BID:
                            ok, cf = send_opt(s, 'sell', p['qty'], 's3_tp'); s3_cash += cf
                            if not ok:
                                opt_cool[u] = now + pd.Timedelta(minutes=2); continue
                        else:
                            dust.add(s); save_dust()
                        held = {}
                    if held and ok_u and cost > 0 and val >= TP_X * cost:   # doubled -> take the profit
                        sold_all = True
                        for s, p in held.items():
                            ok, cf = send_opt(s, 'sell', p['qty'], 's3_tp'); s3_cash += cf
                            if not ok and bids.get(s, 0.0) < DUST_BID:   # worthless leg nobody buys: keep it as dust
                                dust.add(s); save_dust()
                            elif not ok:
                                sold_all = False
                        if not sold_all:
                            opt_cool[u] = now + pd.Timedelta(minutes=OPT_COOL_MIN); continue
                        s3_trips += 1
                        held = {}
                    if not held and u in tape:                  # nothing held -> buy a fresh at-the-money straddle
                        ok, cf = buy_straddle(u, tape[u]['mid']); s3_cash += cf
                        if not ok:
                            opt_cool[u] = now + pd.Timedelta(minutes=OPT_COOL_MIN)
                            alert(f'S3 {u}: option order not filled -> retry in {OPT_COOL_MIN} min')
                except Exception as e:
                    opt_cool[u] = now + pd.Timedelta(minutes=OPT_COOL_MIN)
                    print(hhmm(now), 'S3', u, 'error, retry in', OPT_COOL_MIN, 'min:', e)
            # ---------- S4: snap-back options ----------
            for u in OPT_UNDERLYINGS:
                try:
                    mine = [s for s in s4_open if s.startswith(u + '_')]
                    for s in mine:                              # dead options (bid < 5 cents): keep them, they can recover
                        if s in s4_bids and s4_bids[s] < DUST_BID:
                            s4_open.discard(s); s4_dust.add(s); save_s4()
                    for s in [s for s in s4_dust if s.startswith(u + '_')]:   # a 'dead' option alive again -> manage it normally
                        if s4_bids.get(s, 0.0) >= DUST_BID and raw.get(s, {}).get('qty', 0) > 0:
                            s4_dust.discard(s); s4_open.add(s); save_s4()
                    mine = [s for s in s4_open if s.startswith(u + '_')]
                    sold = False
                    for s in mine:
                        back = False
                        if anchor is not None and done and u in done:
                            px, a = done[u], anchor[u]
                            # near home, or past it: the bet has paid -> sell
                            back = abs(px / a - 1) < S4_EXIT or ('_P_' in s and px < a) or ('_C_' in s and px > a)
                        if s4_killed or stop_time or back:
                            ok, cf = send_opt(s, 'sell', raw[s]['qty'], 's4_exit' if back else 's4_stop'); s4_cash += cf
                            sold = True
                            if ok:
                                s4_open.discard(s); save_s4(); s4_trades += 1
                    if sold:
                        continue
                    mine = [s for s in s4_open if s.startswith(u + '_')]
                    if s4_killed or stop_time or regime_off or mine or anchor is None or not done or u not in done or u not in tape:
                        continue
                    if s4_cool[u] is not None and now < s4_cool[u]:
                        continue
                    if abs(done[u] / anchor[u] - 1) > S4_ENTRY:     # stretched away from the anchor -> bet on the way back
                        ok, cf = buy_s4(u, done[u], anchor[u]); s4_cash += cf
                        if not ok:
                            s4_cool[u] = now + pd.Timedelta(minutes=OPT_COOL_MIN)
                            alert(f'S4 {u}: option order not filled -> retry in {OPT_COOL_MIN} min')
                except Exception as e:
                    s4_cool[u] = now + pd.Timedelta(minutes=OPT_COOL_MIN)
                    print(hhmm(now), 'S4', u, 'error, retry in', OPT_COOL_MIN, 'min:', e)
            if stop_time or s4_killed:                          # dead S4 options with a bid again -> sell them too
                for s in list(s4_dust):
                    if s4_bids.get(s, 0.0) >= DUST_BID and raw.get(s, {}).get('qty', 0) > 0:
                        ok, cf = send_opt(s, 'sell', raw[s]['qty'], 's4_stop'); s4_cash += cf
                        if ok: s4_dust.discard(s); save_s4()
            append_rows(S4_FILE, ['time','s4_cash','s4_value','s4_pnl','s4_trades','anchor'],
                        [[now.isoformat(), s4_cash, s4_value, s4_pnl, s4_trades, json.dumps(anchor)]])
            append_rows(S3_FILE, ['time','s3_cash','s3_value','s3_pnl','s2_pnl','s3_trips'],
                        [[now.isoformat(), s3_cash, s3_value, s3_pnl, s2_pnl, s3_trips]])
            append_rows(EQUITY_FILE, ['time','equity','pnl_today','fills'],
                        [[now.isoformat(), equity, pnl_today, len(cost_log)]])
            avg_cost = round(float(np.mean(cost_log)), 2) if cost_log else None
            print(hhmm(now), '| equity', round(equity), '| PnL today', round(pnl_today),
                  '| S2', round(s2_pnl), '| S3', round(s3_pnl), '(take-profits', s3_trips, ')',
                  '| S4', round(s4_pnl), '(trades', s4_trades, ', open', len(s4_open), ')',
                  '| REGIME OFF' if regime_off else '',
                  '| fills', len(cost_log), '| avg cost bp', avg_cost)
            if MINUTE_TOPIC and int(hhmm(now)[3:]) % MINUTE_EVERY == 0:   # status to the phone every 5 min, no sound
                try:
                    requests.post(f'https://ntfy.sh/{MINUTE_TOPIC}', timeout=3, headers={'Priority': 'min', 'Title': f'{hhmm(now)} PnL {round(pnl_today)}'},
                                  data=f"S2 {round(s2_pnl)} | S3 {round(s3_pnl)} (TP {s3_trips}) | S4 {round(s4_pnl)} (trades {s4_trades}, open {len(s4_open)}){' | REGIME OFF' if regime_off else ''}".encode())
                except Exception:
                    pass
        last_min = minute
    except Exception as e:
        wait = min(wait * 2, 60)
        print(hhmm(datetime.now(timezone.utc)), 'error, waiting', wait, 's:', e)
        if (datetime.now(timezone.utc) - last_ok).total_seconds() > NO_DATA_MIN * 60 and not no_data_warned:
            alert(f'no prices from the server for {NO_DATA_MIN} min (positions still open)')
            no_data_warned = True
    time.sleep(wait)
print('Loop finished for today.')
