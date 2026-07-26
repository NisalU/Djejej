"""
main.py
Entry point: pulls OHLCV data for a list of Binance pairs and runs all
three strategies against each pair on a polling loop.

Usage:
    1. Fill in API_KEY / API_SECRET (use Binance Testnet keys first!).
    2. Adjust SYMBOLS, TIMEFRAME, ACCOUNT_BALANCE, RISK_PCT below.
    3. python main.py

IMPORTANT: sandbox_mode=True targets Binance's testnet. Do not flip this
to False until you have thoroughly paper-traded and understand the risk
of loss. This code is provided for educational purposes only and is not
financial advice.
"""

import time
import logging

import pandas as pd

from execution import BinanceExecutor
from strategies import RSIDivergenceStrategy, HoffmanIRBStrategy, ICTStrategy

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("main")

# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------
API_KEY = "YOUR_BINANCE_API_KEY"
API_SECRET = "YOUR_BINANCE_API_SECRET"
SANDBOX_MODE = True          # keep True until you've fully tested
MARKET_TYPE = "spot"         # or "future"

SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
TIMEFRAME = "15m"
CANDLE_LIMIT = 300
POLL_SECONDS = 60

ACCOUNT_BALANCE = 10_000     # USDT, refresh from exchange in production
RISK_PCT = 0.01              # 1% risk per trade


def ohlcv_to_df(raw) -> pd.DataFrame:
    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)
    return df


def build_strategies(executor, symbol):
    return {
        "rsi_divergence": RSIDivergenceStrategy(executor, symbol, ACCOUNT_BALANCE, RISK_PCT),
        "hoffman_irb": HoffmanIRBStrategy(executor, symbol, ACCOUNT_BALANCE, RISK_PCT),
        "ict": ICTStrategy(executor, symbol, ACCOUNT_BALANCE, RISK_PCT),
    }


def main():
    executor = BinanceExecutor(API_KEY, API_SECRET, sandbox_mode=SANDBOX_MODE, market_type=MARKET_TYPE)

    strategy_book = {symbol: build_strategies(executor, symbol) for symbol in SYMBOLS}

    logger.info(f"Starting bot | sandbox={SANDBOX_MODE} | symbols={SYMBOLS}")

    while True:
        for symbol in SYMBOLS:
            try:
                raw = executor.fetch_ohlcv(symbol, TIMEFRAME, CANDLE_LIMIT)
                df = ohlcv_to_df(raw)

                for name, strat in strategy_book[symbol].items():
                    current_price = df["close"].iloc[-1]

                    # manage any open trade first
                    strat.manage_open_trade(current_price)

                    # look for a new setup only if flat
                    if strat.open_trade is None:
                        result = strat.execute(df.copy())
                        if result:
                            logger.info(f"[{symbol}] {name} -> {result}")

            except Exception as e:
                logger.exception(f"Error processing {symbol}: {e}")

        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
