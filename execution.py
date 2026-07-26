"""
execution.py
Order-execution layer wrapping the `ccxt` library for Binance / Binance Futures.

Covers:
  - Market Buy/Sell Orders
  - Stop-Limit Entry (Buy Stop / Sell Stop)
  - Limit Entry (Buy / Sell Limit)
  - Advanced Trailing Stop Loss

NOTE: This module places REAL or TESTNET orders depending on how the
exchange client is configured. Always start with `sandbox_mode=True` and
paper-trade before risking capital. Nothing here is financial advice.
"""

import time
import logging

import ccxt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("execution")


class BinanceExecutor:
    def __init__(self, api_key: str, api_secret: str, sandbox_mode: bool = True,
                 market_type: str = "spot"):
        """
        market_type: 'spot' or 'future'
        """
        self.exchange = ccxt.binance({
            "apiKey": api_key,
            "secret": api_secret,
            "enableRateLimit": True,
            "options": {"defaultType": market_type},
        })
        if sandbox_mode:
            self.exchange.set_sandbox_mode(True)

    # ---------------------------------------------------------------
    # Market Orders
    # ---------------------------------------------------------------
    def market_buy(self, symbol: str, quantity: float):
        logger.info(f"MARKET BUY {quantity} {symbol}")
        return self.exchange.create_order(symbol, "market", "buy", quantity)

    def market_sell(self, symbol: str, quantity: float):
        logger.info(f"MARKET SELL {quantity} {symbol}")
        return self.exchange.create_order(symbol, "market", "sell", quantity)

    # ---------------------------------------------------------------
    # Limit Entry (Buy Limit / Sell Limit)
    # ---------------------------------------------------------------
    def limit_buy(self, symbol: str, quantity: float, price: float):
        logger.info(f"LIMIT BUY {quantity} {symbol} @ {price}")
        return self.exchange.create_order(symbol, "limit", "buy", quantity, price)

    def limit_sell(self, symbol: str, quantity: float, price: float):
        logger.info(f"LIMIT SELL {quantity} {symbol} @ {price}")
        return self.exchange.create_order(symbol, "limit", "sell", quantity, price)

    # ---------------------------------------------------------------
    # Stop-Limit Entry (Buy Stop / Sell Stop)
    # ---------------------------------------------------------------
    def buy_stop_limit(self, symbol: str, quantity: float, stop_price: float, limit_price: float):
        """
        Places a resting order that triggers a limit BUY once price
        touches stop_price (breakout entry above current price).
        """
        logger.info(f"BUY STOP-LIMIT {quantity} {symbol} stop={stop_price} limit={limit_price}")
        params = {"stopPrice": stop_price}
        return self.exchange.create_order(symbol, "STOP_LOSS_LIMIT", "buy", quantity, limit_price, params)

    def sell_stop_limit(self, symbol: str, quantity: float, stop_price: float, limit_price: float):
        """
        Places a resting order that triggers a limit SELL once price
        touches stop_price (breakdown entry / protective stop below current price).
        """
        logger.info(f"SELL STOP-LIMIT {quantity} {symbol} stop={stop_price} limit={limit_price}")
        params = {"stopPrice": stop_price}
        return self.exchange.create_order(symbol, "STOP_LOSS_LIMIT", "sell", quantity, limit_price, params)

    # ---------------------------------------------------------------
    # Cancel / Utility
    # ---------------------------------------------------------------
    def cancel_order(self, order_id: str, symbol: str):
        return self.exchange.cancel_order(order_id, symbol)

    def get_last_price(self, symbol: str) -> float:
        ticker = self.exchange.fetch_ticker(symbol)
        return ticker["last"]

    def fetch_ohlcv(self, symbol: str, timeframe: str = "15m", limit: int = 300):
        return self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)


class TrailingStopManager:
    """
    Advanced trailing stop loss that can trail by a fixed percentage or by
    a multiple of ATR, and supports "arming" (only starts trailing once a
    minimum profit threshold has been reached).
    """

    def __init__(self, executor: BinanceExecutor, symbol: str, side: str,
                 entry_price: float, quantity: float,
                 trail_pct: float = None, atr_multiple: float = None,
                 arm_profit_pct: float = 0.0):
        assert side in ("long", "short")
        assert trail_pct or atr_multiple, "Provide either trail_pct or atr_multiple"

        self.executor = executor
        self.symbol = symbol
        self.side = side
        self.entry_price = entry_price
        self.quantity = quantity
        self.trail_pct = trail_pct
        self.atr_multiple = atr_multiple
        self.arm_profit_pct = arm_profit_pct

        self.armed = arm_profit_pct == 0.0
        self.stop_price = entry_price * (1 - trail_pct) if side == "long" else entry_price * (1 + trail_pct) \
            if trail_pct else None
        self.best_price = entry_price

    def update(self, current_price: float, current_atr: float = None) -> dict:
        """
        Call this on every new price tick / candle close.
        Returns {'action': 'hold'|'exit', 'stop_price': float}
        """
        if self.side == "long":
            self.best_price = max(self.best_price, current_price)
            profit_pct = (self.best_price - self.entry_price) / self.entry_price
        else:
            self.best_price = min(self.best_price, current_price)
            profit_pct = (self.entry_price - self.best_price) / self.entry_price

        if not self.armed and profit_pct >= self.arm_profit_pct:
            self.armed = True

        if self.armed:
            if self.atr_multiple and current_atr:
                distance = current_atr * self.atr_multiple
            else:
                distance = self.best_price * self.trail_pct

            new_stop = (self.best_price - distance) if self.side == "long" else (self.best_price + distance)

            if self.stop_price is None:
                self.stop_price = new_stop
            elif self.side == "long":
                self.stop_price = max(self.stop_price, new_stop)
            else:
                self.stop_price = min(self.stop_price, new_stop)

        triggered = (
            self.stop_price is not None and (
                (self.side == "long" and current_price <= self.stop_price) or
                (self.side == "short" and current_price >= self.stop_price)
            )
        )

        if triggered:
            if self.side == "long":
                self.executor.market_sell(self.symbol, self.quantity)
            else:
                self.executor.market_buy(self.symbol, self.quantity)
            return {"action": "exit", "stop_price": self.stop_price}

        return {"action": "hold", "stop_price": self.stop_price}
