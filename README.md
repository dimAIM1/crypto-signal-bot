# Crypto signal bot

A Python bot that watches ETH, SOL and BTC around the clock, runs three rule-based trading strategies and sends every action to my phone through Telegram. It has run 24/7 on a Linux server (systemd service) since December 2026.

Before it went live I backtested the strategies on almost seven years of price data (2020–2026), with fees and slippage, and checked that the bot's code reproduces the backtest trade for trade.

## What it does

- Reads 1-hour and 4-hour candles for ETH, SOL and BTC from Hyperliquid's public API.
- Runs one strategy per coin:
  - **Impulse Breakout**, 1h, on ETH: enters on a momentum candle, trails the stop every hour, exits on an opposite momentum candle.
  - **ATR Breakout**, 4h, on SOL: long only; enters when the close breaks the prior 40-bar high above the 200 SMA, with a fixed 3×ATR stop.
  - **Aurora Flow**, 4h, on BTC: long only, a momentum-state system with a trailing 3×ATR stop.
- Sizes every trade to a fixed risk: account × risk % ÷ stop distance.
- Sends a Telegram message for each entry, stop move, close and stop hit, plus a daily status.
- Never joins a trade that was already running when it started, and only messages a stop move once it has moved by at least 0.5R, so the phone isn't spammed every hour.

## How I tested it

The strategy ideas came from scripts published on TradingView. My work was porting them to Python, testing them properly and automating them.

- **Backtest on 2020–2026 data**, with 0.04% fees plus 0.02% slippage per side, filling at the next bar's open, and assuming the stop fills first when a stop and a target fall in the same bar.
- **Monte Carlo**: I cut the history into blocks of whole days and stitched them into thousands of random 2-year paths, to see how often an account with a 3% daily loss limit would fail on histories that didn't happen.
- **Walk-forward split**: 2020–23 in-sample against 2024–26 out-of-sample. One strategy held up (Impulse ETH: 26.9 → 27.9 R per year). The other two earned less than half as much per year in the later period (ATR SOL 17.2 → 7.3; Aurora BTC 15.6 → 7.6). So I measured what a weaker edge would do to the risk before choosing position sizes.
- **Bot = backtest**: I ran the bot's own code on the backtest's price data and compared the two trade by trade. They matched on all 1,198 trades.

The main lesson: a good average can hide a fading result, so I now check how results change over time before I trust them.

## Run it

Needs Python 3.10+.

```bash
pip install -r requirements.txt
cp config.example.json config.json   # add your Telegram bot token and chat id
python bot.py --find-chat            # prints your chat id after you message the bot
python bot.py --test                 # sends one test message
python bot.py --replay 30            # shows what it would have sent over the last 30 days
python bot.py                        # runs forever
```

On a Linux server, `signal-bot.service` runs it as a systemd service that restarts itself.

## Files

| File | Purpose |
|---|---|
| `bot.py` | Main loop: candles, Impulse strategy, position sizing, Telegram |
| `strategies.py` | ATR Breakout and Aurora Flow, ported 1:1 from the backtests |
| `config.example.json` | Settings template (strategy and risk % per coin, account size, Telegram) |
| `signal-bot.service` | systemd unit for running it on a server |

This public version is signals only: it tells you what to do and never places orders.

## Limits

- Backtests can only reuse 2020–2026 market behaviour. Some settings were tuned on the same data, so the edge is probably overstated.
- Two of the three strategies have weakened since 2024.
- The full research (backtests, Monte Carlo, walk-forward) is in my [strategy-backtesting](https://github.com/dimAIM1/strategy-backtesting) repo.
- Not financial advice. A personal project.
