# Multi-Strategy Binance Trading Bot

Three independent strategies sharing a common indicator/execution library.

## Structure
- `indicators.py` — RSI divergence, stochastic crossover, ATR volatility filter,
  Fair Value Gaps, CHoCH, Hoffman overlay, Hoffman IRB setup.
- `position_sizing.py` — risk-based dynamic position sizing.
- `execution.py` — Binance order execution via `ccxt` (market, limit, stop-limit)
  plus an ATR/percent-based advanced trailing stop manager.
- `strategies.py` — `RSIDivergenceStrategy`, `HoffmanIRBStrategy`, `ICTStrategy`.
- `main.py` — polling loop that runs all three strategies across a symbol list.

## Setup
```bash
pip install -r requirements.txt
```
Fill in `API_KEY` / `API_SECRET` in `main.py` (use Binance **Testnet** keys
first — https://testnet.binance.vision/). Leave `SANDBOX_MODE = True` until
you've validated behavior on historical/paper data.

```bash
python main.py
```

## Notes & Risk Disclosure
- This is educational code, not financial advice, and not a guaranteed-profitable
  system. Backtest thoroughly on your own data before considering live use.
- The Hoffman IRB and ICT (FVG/CHoCH) definitions here are common heuristic
  interpretations of those concepts, not official proprietary implementations.
- Always test with `sandbox_mode=True` (Binance testnet) and small size before
  risking real capital. Crypto markets are highly volatile — you can lose
  more than you intend even with stop-losses, due to slippage and gaps.
