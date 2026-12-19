"""4-hour strategies for the signal bot, ported 1:1 from the backtests that produced the Monte Carlo numbers.

ATR Breakout (backtest/tv_random/prop_atr.py atrbo_raw, long only, eLen 40, xLen 20, SMA 200, stop 3 x ATR(20, SMA of TR))
  signal on the 4h close: close crosses above the prior 40-bar high while above SMA 200
  fill at the next open, stop = signal close - 3 ATR (fixed), skipped if the open is already below the stop
  exit: close below the prior 20-bar low -> close at the next open
Aurora Flow, tuned set B (backtest/tv_random/batch4.py aurora_flow: zLen 32, smooth 8, minThr 0.3, EMA 100, stop 3 ATR14,
  minEff 0.2, effLen 30), long only
  signal on the 4h close when the setup turns on; fill at the next open
  trailing stop recomputed at every 4h close: max(previous, close - 3 ATR14) (first value set at the fill bar's close)
  exit: momentum state flips to -1 -> close at the next open
  The backtest has no stop during the fill bar; the bot sends signal close - 3 ATR14 with the order as protection.

replay_*() return (events, position) in the same shape as bot.replay(): events are (bar open time, kind, dict)."""
from __future__ import annotations

import numpy as np
import pandas as pd


# ───────────── indicators (same definitions as backtest/tv_random/common.py, batch2/3/4) ─────────────
def rma(x, n):
    x = np.asarray(x, float); out = np.full(len(x), np.nan); s = 0.0; c = 0; prev = np.nan
    for i, v in enumerate(x):
        if np.isnan(v):
            out[i] = prev; continue
        if c < n:
            s += v; c += 1
            if c == n:
                prev = s / n
        else:
            prev = (prev * (n - 1) + v) / n
        out[i] = prev
    return out


def ema(x, n):
    x = np.asarray(x, float); out = np.full(len(x), np.nan); a = 2.0 / (n + 1); e = np.nan; s = 0.0; c = 0
    for i, v in enumerate(x):
        if np.isnan(e):
            s += v; c += 1
            if c == n:
                e = s / n
        else:
            e = a * v + (1 - a) * e
        out[i] = e
    return out


def ema_nan(x, n):
    x = np.asarray(x, float); out = np.full(len(x), np.nan); ok = np.flatnonzero(~np.isnan(x))
    if len(ok):
        out[ok[0]:] = ema(x[ok[0]:], n)
    return out


def sma(x, n):
    return pd.Series(x).rolling(n).mean().values


def stdev(x, n):
    return pd.Series(x).rolling(n).std(ddof=0).values


def true_range(h, l, c):
    pc = np.r_[np.nan, c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc))); tr[0] = h[0] - l[0]
    return tr


def shift(x, k=1):
    out = np.full(len(x), np.nan); out[k:] = x[:-k]; return out


def highest(x, n):
    return pd.Series(x).rolling(n).max().values


def lowest(x, n):
    return pd.Series(x).rolling(n).min().values


def eff_ratio(c, n):
    net = np.abs(c - shift(c, n)); path = pd.Series(np.abs(np.diff(c, prepend=np.nan))).rolling(n).sum().values
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(path > 0, net / path, 0.0)


def zscore(x, n):
    return (x - sma(x, n)) / stdev(x, n)


ATR_P = dict(eLen=40, xLen=20, tLen=200, stopM=3.0, atrLen=20)
AUR_P = dict(zLen=32, smooth=8, minThr=0.3, trendLen=100, stopM=3.0, minEff=0.2, effLen=30)


def _ev(coin, strat, bar_h):
    return dict(coin=coin, strat=strat, bar_h=bar_h)


# ───────────── ATR Breakout ─────────────
def replay_atr(df: pd.DataFrame, coin: str, risk_usd: float, p: dict = ATR_P):
    o, h, l, c = (df[k].values for k in "ohlc"); t = df.index; N = len(c)
    eH = shift(highest(h, p["eLen"])); xL = shift(lowest(l, p["xLen"]))
    at = sma(true_range(h, l, c), p["atrLen"]); tr = sma(c, p["tLen"])
    ev = []; base = _ev(coin, "ATR", 4)
    d = 0; entry = stop = R = np.nan; fill_t = None
    pend = None; p_close = False
    for i in range(1, N):
        # orders from the previous close fill at this open
        if p_close and d:
            ev.append((t[i], "closed_opposite", dict(base, price=o[i], dir=d, fill_t=fill_t))); d = 0
        p_close = False
        if pend is not None:
            ps, pr = pend; pend = None
            if o[i] > ps:                                   # backtest skips the trade if it opens below the stop
                d = 1; entry = o[i]; stop = ps; R = pr; fill_t = str(t[i])
                ev.append((t[i], "filled", dict(base, price=o[i], dir=1, stop=stop, fill_t=fill_t)))
            else:
                ev.append((t[i], "entry_void", dict(base, price=o[i], dir=1, stop=ps)))
        if d:
            if o[i] <= stop or l[i] <= stop:
                ev.append((t[i], "stop_hit", dict(base, stop=stop, dir=1, price=min(o[i], stop), fill_t=fill_t))); d = 0
        if d:
            if c[i] < xL[i]:
                ev.append((t[i], "close_signal", dict(base, dir=1, price=c[i], fill_t=fill_t))); p_close = True
            continue
        if np.isnan(tr[i]) or np.isnan(eH[i - 1]) or np.isnan(xL[i]) or np.isnan(at[i]):
            continue
        if p_close:
            continue
        if c[i] > eH[i] and c[i - 1] <= eH[i - 1] and c[i] > tr[i]:
            dist = p["stopM"] * at[i]; ps = c[i] - dist; pend = (ps, dist)
            ev.append((t[i], "entry_signal", dict(base, dir=1, close=c[i], stop=ps, qty=risk_usd / dist,
                                                  value=risk_usd / dist * c[i], risk=risk_usd, reverse=False)))
    pos = dict(dir=d, entry=entry, stop=stop, R=R, ext=np.nan, pending=1 if pend else 0,
               pending_stop=pend[0] if pend else np.nan, pending_close=p_close, fill_t=fill_t if d else None)
    return ev, pos


# ───────────── Aurora Flow (set B) ─────────────
def replay_aurora(df: pd.DataFrame, coin: str, risk_usd: float, p: dict = AUR_P):
    o, h, l, c = (df[k].values for k in "ohlc"); t = df.index; N = len(c)
    src = (h + l + 2 * c) / 4; at = rma(true_range(h, l, c), 14); te = ema(c, p["trendLen"])
    eff = eff_ratio(c, p["effLen"]); vr = at / sma(at, 50)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.nan_to_num(np.log(src / shift(src)))
    ew = np.empty(N); ew[0] = lr[0] ** 2
    for i in range(1, N):
        ew[i] = 0.94 * ew[i - 1] + 0.06 * lr[i] ** 2
    zp = ema_nan(zscore(src, p["zLen"]), p["smooth"]); zv = ema_nan(zscore(np.sqrt(ew), p["zLen"]), p["smooth"] * 2)
    thr = np.maximum(np.abs(zv), p["minThr"])
    ev = []; base = _ev(coin, "AUR", 4)
    d = 0; entry = stop = R = np.nan; fill_t = None; first = False
    pend = None; p_close = False; nal = 0; prev_setup = False
    for i in range(1, N):
        if p_close and d:
            ev.append((t[i], "closed_opposite", dict(base, price=o[i], dir=d, fill_t=fill_t))); d = 0
        p_close = False
        if pend is not None:
            ps, pr = pend; pend = None
            d = 1; entry = o[i]; stop = ps; R = pr; fill_t = str(t[i]); first = True
            ev.append((t[i], "filled", dict(base, price=o[i], dir=1, stop=stop, fill_t=fill_t)))
        if d and not first:                                # backtest: no stop during the fill bar
            if o[i] <= stop or l[i] <= stop:
                ev.append((t[i], "stop_hit", dict(base, stop=stop, dir=1, price=min(o[i], stop), fill_t=fill_t))); d = 0
        if np.isnan(zp[i]) or np.isnan(thr[i]) or np.isnan(vr[i]):
            prev_setup = False; first = False; continue
        nal = 1 if zp[i] > thr[i] else -1 if zp[i] < -thr[i] else nal
        setup = eff[i] >= p["minEff"] and vr[i] < 1.8 and nal == 1 and c[i] > te[i]
        if d:
            ns = c[i] - p["stopM"] * at[i]
            new = ns if first else max(stop, ns)
            if new != stop:
                stop = new
                ev.append((t[i], "move_stop", dict(base, dir=1, stop=stop, fill_t=fill_t)))
            first = False
            if nal == -1:
                ev.append((t[i], "close_signal", dict(base, dir=1, price=c[i], fill_t=fill_t))); p_close = True
        elif setup and not prev_setup and pend is None:
            dist = p["stopM"] * at[i]; ps = c[i] - dist; pend = (ps, dist)
            ev.append((t[i], "entry_signal", dict(base, dir=1, close=c[i], stop=ps, qty=risk_usd / dist,
                                                  value=risk_usd / dist * c[i], risk=risk_usd, reverse=False)))
        prev_setup = setup
    pos = dict(dir=d, entry=entry, stop=stop, R=R, ext=np.nan, pending=1 if pend else 0,
               pending_stop=pend[0] if pend else np.nan, pending_close=p_close, fill_t=fill_t if d else None)
    return ev, pos
