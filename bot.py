"""Crypto signal bot – Impulse Breakout (1h) + ATR Breakout (4h) + Aurora Flow (4h), one strategy per coin.

Reads closed candles from Hyperliquid's public API, runs the same rules the backtests used (see strategies.py and the
backtest repo), and sends a Telegram message for every action: entry, stop move, close, stop hit. Signals only: it never
places orders.

Usage:
  python bot.py --replay 60      # show what it would have sent over the last 60 days (no Telegram)
  python bot.py --test           # send one test message to Telegram
  python bot.py --find-chat      # print your Telegram chat id after you message your bot
  python bot.py --once           # check the last closed candle once, then exit
  python bot.py                  # run forever: candles ~30 s after every hourly close
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import strategies

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.json"
STATE = HERE / "state.json"
LOG = HERE / "bot.log"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(LOG, encoding="utf-8"), logging.StreamHandler(sys.stdout)])
log = logging.getLogger("bot")

DEFAULTS = dict(coins=["ETH", "SOL"], account_size=200000.0, risk_pct=0.5,
                strategies=None,             # {"ETH": {"strat": "IMP", "risk_pct": 0.4}, ...}; None = Impulse on every coin
                range_mult=2.5, close_loc=0.70, breakout_len=30, atr_len=14,
                use_htf=True, use_volume=True, use_weekday=True, allow_long=True, allow_short=True,
                stop_mult=2.5, trail_on=True, trail_after_r=4.0, trail_mult=6.0, trail_step_r=0.0,
                notify_stop_step_r=0.5, heartbeat_hour_utc=8,
                telegram_bot_token="", telegram_chat_id="")

STRAT_NAME = {"IMP": "Impulse 1h", "ATR": "ATR Breakout 4h", "AUR": "Aurora 4h"}
BAR_H = {"IMP": 1, "ATR": 4, "AUR": 4}


def load_config() -> dict:
    cfg = dict(DEFAULTS)
    if CONFIG.exists():
        cfg.update(json.loads(CONFIG.read_text(encoding="utf-8")))
    if not cfg.get("strategies"):
        cfg["strategies"] = {c: {"strat": "IMP", "risk_pct": cfg["risk_pct"]} for c in cfg["coins"]}
    return finish_config(cfg)


def finish_config(cfg: dict) -> dict:
    """Build the strategy slots. A coin may list several strategies, e.g. "SOL": [{"strat": "ATR", ...}, {"strat": "IMP", ...}].
    Slot id = the coin for its first strategy (keeps the old state keys), "COIN-STRAT" for the others."""
    slots = []
    for coin, spec in cfg["strategies"].items():
        for n, s in enumerate(spec if isinstance(spec, list) else [spec]):
            slots.append(dict(sid=coin if n == 0 else f"{coin}-{s['strat']}", coin=coin, strat=s["strat"],
                              risk_pct=float(s.get("risk_pct", cfg["risk_pct"]))))
    cfg["slots"] = slots
    cfg["coins"] = list(cfg["strategies"])
    return cfg


def slot(cfg: dict, sid: str) -> dict:
    return next(s for s in cfg["slots"] if s["sid"] == sid)


def slots_of(cfg: dict, coin: str) -> list[dict]:
    return [s for s in cfg["slots"] if s["coin"] == coin]


def slot_name(s: dict) -> str:
    return f"{s['coin']} {STRAT_NAME[s['strat']]} {s['risk_pct']}%"


# ───────────────────────── data ─────────────────────────
def _post(body: dict):
    data = json.dumps(body).encode()
    for attempt in range(5):
        try:
            req = urllib.request.Request("https://api.hyperliquid.xyz/info", data=data,
                                         headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=30).read())
        except Exception as e:
            log.warning("hyperliquid request failed (%s), retry %d", e, attempt + 1)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("hyperliquid not reachable")


def fetch_candles(coin: str, days: int = 205, interval: str = "1h") -> pd.DataFrame:
    now = int(time.time() * 1000)
    rows = _post({"type": "candleSnapshot", "req": {"coin": coin, "interval": interval,
                                                    "startTime": now - days * 86_400_000, "endTime": now}})
    df = pd.DataFrame(rows)
    df = df[df["T"].astype("int64") < now]                     # closed candles only
    out = pd.DataFrame({k: df[k].astype(float).values for k in ["o", "h", "l", "c", "v"]},
                       index=pd.to_datetime(df["t"].astype("int64"), unit="ms", utc=True))
    return out[~out.index.duplicated()].sort_index()


def mids() -> dict:
    return {k: float(v) for k, v in _post({"type": "allMids"}).items() if not k.startswith("@")}


# ───────────────────────── Impulse Breakout ─────────────────────────
def rma(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(x.size, np.nan)
    if x.size < n:
        return out
    out[n - 1] = x[:n].mean()
    for i in range(n, x.size):
        out[i] = (out[i - 1] * (n - 1) + x[i]) / n
    return out


def indicators(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    o, h, l, c, v = (df[k].values for k in "ohlcv")
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc))); tr[0] = h[0] - l[0]
    atr = rma(tr, cfg["atr_len"])
    rng = h - l
    hi_prev = pd.Series(h).rolling(cfg["breakout_len"]).max().shift(1).values
    lo_prev = pd.Series(l).rolling(cfg["breakout_len"]).min().shift(1).values
    with np.errstate(invalid="ignore", divide="ignore"):
        cloc = np.where(rng > 0, (c - l) / rng, 0.5)
    atr1 = np.r_[np.nan, atr[:-1]]
    big = (rng > 0) & (rng >= cfg["range_mult"] * atr1)
    raw_l = big & (cloc >= cfg["close_loc"]) & (c > hi_prev)
    raw_s = big & (cloc <= 1 - cfg["close_loc"]) & (c < lo_prev)
    ok_l = np.full(c.size, cfg["allow_long"]); ok_s = np.full(c.size, cfg["allow_short"])
    if cfg["use_htf"]:
        dclose = df["c"].resample("D").last().dropna()
        ema = dclose.ewm(span=50, adjust=False).mean()
        ema.iloc[:50] = np.nan
        prev = ema.shift(1).reindex(df.index.floor("D")).values       # EMA of the last COMPLETED day
        ok_l &= ~np.isnan(prev) & (c > prev); ok_s &= ~np.isnan(prev) & (c < prev)
    else:
        prev = np.full(c.size, np.nan)
    if cfg["use_volume"]:
        va = pd.Series(v).rolling(20).mean().values
        vok = (va > 0) & (v > 1.5 * va); ok_l &= vok; ok_s &= vok
    if cfg["use_weekday"]:
        wk = (df.index + pd.Timedelta(hours=1)).day_of_week < 5     # weekday of the candle's CLOSE time (UTC)
        ok_l &= wk; ok_s &= wk
    return pd.DataFrame(dict(o=o, h=h, l=l, c=c, atr=atr, raw_l=raw_l, raw_s=raw_s,
                             go_l=raw_l & ok_l & ~np.isnan(atr), go_s=raw_s & ok_s & ~np.isnan(atr), dema=prev),
                        index=df.index)


def replay(ind: pd.DataFrame, cfg: dict, coin: str) -> tuple[list, dict]:
    """Walk the candles like the Pine strategy does. Returns (events, current position)."""
    ev = []
    d = 0; entry = stop = R = ext = np.nan; f_t = None
    p_dir = 0; p_stop = p_r = np.nan; p_close = False
    risk_usd = cfg["account_size"] * cfg["risk_pct"] / 100
    for r in ind.itertuples():
        t = r.Index
        # orders placed at the previous close fill at this open
        if p_close and d != 0:
            ev.append((t, "closed_opposite", dict(price=r.o, dir=d, fill_t=f_t)))
            d = 0
        p_close = False
        if p_dir != 0:
            if d == -p_dir:
                ev.append((t, "closed_reversal", dict(price=r.o, dir=d, fill_t=f_t)))
            d = p_dir; entry = r.o; stop = p_stop; R = p_r; ext = r.h if d == 1 else r.l; f_t = str(t)
            ev.append((t, "filled", dict(price=r.o, dir=d, stop=stop, fill_t=f_t)))
        p_dir = 0
        # stop inside this candle
        if d != 0:
            adv = r.l if d == 1 else r.h
            if d * (r.o - stop) <= 0 or d * (adv - stop) <= 0:
                ev.append((t, "stop_hit", dict(stop=stop, dir=d, price=r.o if d * (r.o - stop) <= 0 else stop, fill_t=f_t)))
                d = 0
        if np.isnan(r.atr):
            continue
        # at the close: trailing stop
        if d != 0:
            ext = max(ext, r.h) if d == 1 else min(ext, r.l)
            if cfg["trail_on"] and d * (ext - entry) >= cfg["trail_after_r"] * R:
                ns = ext - d * cfg["trail_mult"] * r.atr
                new = max(stop, ns) if d == 1 else min(stop, ns)
                # trail_step_r = 0 moves the stop every hour it improves (exactly as the backtest)
                if d * (new - stop) > 0 and d * (new - stop) >= cfg["trail_step_r"] * R:
                    stop = new
                    ev.append((t, "move_stop", dict(dir=d, stop=stop, fill_t=f_t)))
        # opposite momentum candle
        opp = (d == 1 and r.raw_s) or (d == -1 and r.raw_l)
        go_rev = (d == 1 and r.go_s) or (d == -1 and r.go_l)
        if opp and not go_rev:
            ev.append((t, "close_signal", dict(dir=d, price=r.c, fill_t=f_t)))
            p_close = True
        # new entry
        if (r.go_l and d != 1) or (r.go_s and d != -1):
            nd = 1 if r.go_l else -1
            dist = cfg["stop_mult"] * r.atr
            p_dir = nd; p_stop = r.c - nd * dist; p_r = dist
            ev.append((t, "entry_signal", dict(dir=nd, close=r.c, stop=p_stop, qty=risk_usd / dist,
                                               value=risk_usd / dist * r.c, risk=risk_usd, reverse=(d == -nd))))
    pos = dict(dir=d, entry=entry, stop=stop, R=R, ext=ext, pending=p_dir, pending_stop=p_stop, pending_close=p_close,
               fill_t=f_t if d else None)
    return [(t, k, {"coin": coin, "strat": "IMP", "bar_h": 1, **x}) for t, k, x in ev], pos


def coin_replay(cfg: dict, sl: dict, df: pd.DataFrame | None = None):
    """(events, position, newest closed bar, bar hours) for one strategy slot."""
    ev, pos, newest, bar = _coin_replay(cfg, sl, df)
    return [(t, k, dict(x, sid=sl["sid"])) for t, k, x in ev], pos, newest, bar


def _coin_replay(cfg: dict, sl: dict, df: pd.DataFrame | None = None):
    coin, st = sl["coin"], sl["strat"]; ccfg = dict(cfg, risk_pct=sl["risk_pct"])
    risk_usd = cfg["account_size"] * ccfg["risk_pct"] / 100
    if st == "IMP":
        df = fetch_candles(coin) if df is None else df
        ev, pos = replay(indicators(df, ccfg), ccfg, coin)
    elif st in ("ATR", "AUR"):
        df = fetch_candles(coin, days=820, interval="4h") if df is None else df
        ev, pos = (strategies.replay_atr if st == "ATR" else strategies.replay_aurora)(df, coin, risk_usd)
    else:
        raise ValueError(f"unknown strategy {st} for {coin}")
    newest = df.index[-1]; bar = BAR_H[st]
    # key of the trade the account holds (or is entering now): its fill time
    pos["key"] = str(newest + pd.Timedelta(hours=bar)) if pos.get("pending") else pos.get("fill_t")
    if pos.get("pending_close"):
        pos["key"] = None
    return ev, pos, newest, bar


def fmt(x: float) -> str:
    return f"{x:,.4f}" if x < 10 else f"{x:,.2f}"


def message(t, kind: str, x: dict) -> str | None:
    side = "LONG" if x["dir"] == 1 else "SHORT"
    coin = x["coin"]; tag = f"[{STRAT_NAME.get(x.get('strat', 'IMP'), '')}]"
    when = (t + pd.Timedelta(hours=x.get("bar_h", 1))).strftime("%d %b %H:%M UTC")
    if kind == "entry_signal":
        pre = f"First CLOSE your {'SHORT' if x['dir'] == 1 else 'LONG'} {coin}, then:\n" if x["reverse"] else ""
        return (f"🟢 {pre}{'BUY / LONG' if x['dir'] == 1 else 'SELL / SHORT'} {coin} (market, now) {tag}\n"
                f"Size: {x['qty']:.4f} {coin}  (~${x['value']:,.0f})\n"
                f"STOP LOSS: {fmt(x['stop'])}\n"
                f"Risk: ${x['risk']:,.0f}  | Isolated margin, 5x is plenty\n"
                f"Signal candle closed {when} at {fmt(x['close'])}")
    if kind == "move_stop":
        return f"🔧 MOVE STOP {coin} {side} to {fmt(x['stop'])} (trailing stop) {tag} [{when}]"
    if kind == "close_signal":
        why = "opposite momentum candle" if x.get("strat", "IMP") == "IMP" else \
            "close below the 20-bar low" if x["strat"] == "ATR" else "momentum turned down"
        return f"🔴 CLOSE {coin} {side} now (market). Reason: {why} {tag} [{when}]"
    if kind == "stop_hit":
        return (f"⚠️ {coin} {side}: price reached the stop {fmt(x['stop'])}. "
                f"Check that the position is closed. {tag} [{t.strftime('%d %b %H:%M UTC')} candle]")
    if kind == "entry_void":
        return f"ℹ️ {coin}: the {tag} entry was cancelled – price opened below its stop. Close it if it was opened."
    return None


# ───────────────────────── telegram / state ─────────────────────────
def telegram(cfg: dict, text: str) -> None:
    log.info("MSG: %s", text.replace("\n", " | "))
    if not (cfg["telegram_bot_token"] and cfg["telegram_chat_id"]):
        log.info("(Telegram not configured – message only logged)")
        return
    try:
        data = json.dumps({"chat_id": cfg["telegram_chat_id"], "text": text}).encode()
        req = urllib.request.Request(f"https://api.telegram.org/bot{cfg['telegram_bot_token']}/sendMessage",
                                     data=data, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=15).read()
    except Exception as e:
        log.warning("Telegram send failed: %s", e)


def load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def save_state(s: dict) -> None:
    STATE.write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")


ACTION_KINDS = ("entry_signal", "move_stop", "close_signal", "stop_hit", "entry_void")


def daily_summary(cfg: dict, state: dict) -> str:
    """Daily 'alive' message with each strategy's current position."""
    lines = ["☀️ Bot alive."]
    for sl in cfg["slots"]:
        p = state.get(f"pos_{sl['sid']}") or {}
        d = int(p.get("dir") or 0)
        side = {1: "LONG", -1: "SHORT", 0: "flat"}[d]
        lines.append(f"{slot_name(sl)}: {side}" + (f", stop {fmt(p['stop'])}" if d and p.get("stop") else ""))
    return "\n".join(lines)


def check(cfg: dict, state: dict, send: bool = True) -> None:
    """Process every closed candle not yet handled, for each strategy slot."""
    for sl in cfg["slots"]:
        sid, coin, st = sl["sid"], sl["coin"], sl["strat"]
        if state.get(f"strat_{sid}") != st:                 # new coin or strategy changed: start fresh
            for k in (f"last_{sid}", f"pos_{sid}", f"notified_stop_{sid}", f"skip_{sid}"):
                state.pop(k, None)
            state[f"strat_{sid}"] = st
        events, pos, newest, bar = coin_replay(cfg, sl)
        last_done = pd.Timestamp(state.get(f"last_{sid}", "1970-01-01T00:00:00Z"))
        if last_done.tzinfo is None:
            last_done = last_done.tz_localize("UTC")
        if f"last_{sid}" not in state:
            log.info("%s %s: first run, starting from candle %s (position now: %s)", coin, st, newest,
                     {1: "LONG", -1: "SHORT", 0: "FLAT"}[pos["dir"]])
            if pos.get("key"):
                state[f"skip_{sid}"] = pos["key"]            # never join a trade that is already running
                if send:
                    telegram(cfg, f"ℹ️ {slot_name(sl)}: the strategy is already in a trade that started before the "
                                  f"bot took over this coin. Waiting for the next signal.")
        else:
            skip = state.get(f"skip_{sid}")
            for t, kind, x in events:
                if t <= last_done:
                    continue
                if kind == "filled":
                    state[f"notified_stop_{sid}"] = x["stop"]
                if kind == "move_stop":
                    # the stop moves whenever it improves, but a message only goes out once it has moved by
                    # at least notify_stop_step_r x 1R since the last message
                    last_n = state.get(f"notified_stop_{sid}")
                    R = pos.get("R") or 0
                    due = last_n is None or not R or abs(x["stop"] - last_n) >= cfg["notify_stop_step_r"] * R
                    x["notify"] = bool(due)
                    if due:
                        state[f"notified_stop_{sid}"] = x["stop"]
                if skip is not None and x.get("fill_t") == skip:
                    log.info("%s: %s for a skipped trade (%s) – ignored", coin, kind, skip)
                    continue
                msg = message(t, kind, x) if x.get("notify", True) else None
                if msg and send:
                    telegram(cfg, msg)
        state[f"last_{sid}"] = str(newest)
        state[f"pos_{sid}"] = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in pos.items()}
        if state.get(f"skip_{sid}") and (pos.get("key") is None or state[f"skip_{sid}"] != pos.get("key")):
            state.pop(f"skip_{sid}", None)                   # skipped trade is over
    # daily heartbeat so you know the bot is alive
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if datetime.now(timezone.utc).hour >= cfg["heartbeat_hour_utc"] and state.get("heartbeat") != today and send:
        telegram(cfg, daily_summary(cfg, state))
        state["heartbeat"] = today
    save_state(state)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=int, help="print the messages of the last N days (nothing is sent)")
    ap.add_argument("--test", action="store_true", help="send a Telegram test message")
    ap.add_argument("--once", action="store_true", help="check once and exit")
    ap.add_argument("--find-chat", action="store_true", help="print the chat id of whoever messaged your bot")
    a = ap.parse_args()
    cfg = load_config()

    if a.find_chat:
        if not cfg["telegram_bot_token"]:
            print("Put telegram_bot_token in config.json first."); return
        url = f"https://api.telegram.org/bot{cfg['telegram_bot_token']}/getUpdates"
        upd = json.loads(urllib.request.urlopen(url, timeout=15).read()).get("result", [])
        chats = {(u.get("message") or {}).get("chat", {}).get("id") for u in upd} - {None}
        print("Chat ids found:", chats or "none – send any message to your bot in Telegram first, then run this again")
        return

    if a.replay:
        since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=a.replay)
        for sl in cfg["slots"]:
            events, pos, _, _ = coin_replay(cfg, sl)
            print(f"\n===== {slot_name(sl)}: messages since {since:%d %b %Y} =====")
            for t, kind, x in events:
                if t >= since:
                    m = message(t, kind, x)
                    if m:
                        print("-" * 60 + "\n" + m)
            print(f"\nNow: {({1: 'LONG', -1: 'SHORT', 0: 'FLAT'})[pos['dir']]}"
                  + (f", stop {fmt(pos['stop'])}" if pos["dir"] else ""))
        return
    if a.test:
        telegram(cfg, "✅ Test from your crypto signal bot. Messages will arrive here.")
        return

    state = load_state()
    if a.once:
        check(cfg, state); return
    telegram(cfg, "🤖 Bot running (signals only). " + " | ".join(slot_name(sl) for sl in cfg["slots"]))
    while True:
        try:
            check(cfg, state)
        except Exception as e:
            log.exception("check failed: %s", e)
        nxt = (time.time() // 3600 + 1) * 3600 + 30              # 30 s after the next hourly close
        time.sleep(max(5, nxt - time.time()))


if __name__ == "__main__":
    main()
