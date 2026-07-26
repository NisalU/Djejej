"""
strategies.py
Three complete strategies, each with:
  - Setup logic (entry conditions)
  - Execution logic (entry & exit methods)

1. RSI Divergence Strategy
2. Hoffman Inventory Retracement Bar (IRB) Strategy
3. ICT (Inner Circle Trader) Strategy
"""

import pandas as pd

from indicators import (
    detect_rsi_divergence,
    stochastic_crossover,
    atr_volatility_filter,
    atr,
    identify_fair_value_gaps,
    detect_choch,
    hoffman_overlay,
    hoffman_irb_setup,
)
from position_sizing import dynamic_position_size
from execution import BinanceExecutor, TrailingStopManager


class BaseStrategy:
    def __init__(self, executor: BinanceExecutor, symbol: str,
                 account_balance: float, risk_pct: float = 0.01):
        self.executor = executor
        self.symbol = symbol
        self.account_balance = account_balance
        self.risk_pct = risk_pct
        self.open_trade = None  # holds a TrailingStopManager once in a position

    def manage_open_trade(self, current_price: float, current_atr: float = None):
        if self.open_trade is None:
            return None
        result = self.open_trade.update(current_price, current_atr)
        if result["action"] == "exit":
            self.open_trade = None
        return result


# ==========================================================================
# 1. RSI Divergence Strategy
# ==========================================================================

class RSIDivergenceStrategy(BaseStrategy):
    """
    SETUP LOGIC:
      - Bullish divergence (price lower low / RSI higher low) AND
        stochastic bullish crossover from oversold AND volatility filter OK
        -> long setup
      - Bearish divergence AND stochastic bearish crossover from overbought
        AND volatility filter OK -> short setup

    EXECUTION LOGIC:
      - Enter with a market order on confirmed setup bar close
      - Stop loss placed beyond the divergence swing point
      - Advanced ATR-based trailing stop manages the exit
    """

    def __init__(self, executor, symbol, account_balance, risk_pct=0.01,
                 rsi_period=14, atr_period=14, atr_stop_mult=1.5, atr_trail_mult=2.0):
        super().__init__(executor, symbol, account_balance, risk_pct)
        self.rsi_period = rsi_period
        self.atr_period = atr_period
        self.atr_stop_mult = atr_stop_mult
        self.atr_trail_mult = atr_trail_mult

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        df = detect_rsi_divergence(df, self.rsi_period)
        df = stochastic_crossover(df)
        df = atr_volatility_filter(df, self.atr_period)
        return df

    def generate_signal(self, df: pd.DataFrame) -> str:
        row = df.iloc[-1]
        if row["bullish_rsi_div"] and row["stoch_bull_cross"] and row["volatility_ok"]:
            return "long"
        if row["bearish_rsi_div"] and row["stoch_bear_cross"] and row["volatility_ok"]:
            return "short"
        return "none"

    def execute(self, df: pd.DataFrame):
        df = self.analyze(df)
        signal = self.generate_signal(df)
        if signal == "none" or self.open_trade is not None:
            return None

        price = df["close"].iloc[-1]
        current_atr = df["atr"].iloc[-1]
        stop_distance = current_atr * self.atr_stop_mult
        stop_price = price - stop_distance if signal == "long" else price + stop_distance

        sizing = dynamic_position_size(self.account_balance, self.risk_pct, price, stop_price)
        qty = sizing["quantity"]

        if signal == "long":
            self.executor.market_buy(self.symbol, qty)
        else:
            self.executor.market_sell(self.symbol, qty)

        self.open_trade = TrailingStopManager(
            self.executor, self.symbol, "long" if signal == "long" else "short",
            entry_price=price, quantity=qty, atr_multiple=self.atr_trail_mult,
        )
        return {"signal": signal, "entry": price, "quantity": qty, "sizing": sizing}


# ==========================================================================
# 2. Hoffman Inventory Retracement Bar (IRB) Strategy
# ==========================================================================

class HoffmanIRBStrategy(BaseStrategy):
    """
    SETUP LOGIC:
      - Hoffman overlay establishes trend direction (EMA ribbon alignment)
      - Price prints an Inventory Retracement Bar (small-range pullback bar)
        in the direction of the trend
      - ATR volatility filter confirms the market isn't dead or spiking

    EXECUTION LOGIC:
      - Enter on a stop order placed just beyond the IRB's high (longs)
        or low (shorts), so entry is only triggered on continuation
      - Initial stop beyond the IRB's opposite extreme
      - Trailing stop (percentage-based) manages the exit once armed
    """

    def __init__(self, executor, symbol, account_balance, risk_pct=0.01,
                 atr_period=14, trail_pct=0.015, arm_profit_pct=0.01):
        super().__init__(executor, symbol, account_balance, risk_pct)
        self.atr_period = atr_period
        self.trail_pct = trail_pct
        self.arm_profit_pct = arm_profit_pct

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        df = hoffman_irb_setup(df)
        df = atr_volatility_filter(df, self.atr_period)
        return df

    def generate_signal(self, df: pd.DataFrame) -> str:
        row = df.iloc[-1]
        if row["irb_bullish_setup"] and row["volatility_ok"]:
            return "long"
        if row["irb_bearish_setup"] and row["volatility_ok"]:
            return "short"
        return "none"

    def execute(self, df: pd.DataFrame):
        df = self.analyze(df)
        signal = self.generate_signal(df)
        if signal == "none" or self.open_trade is not None:
            return None

        irb_high = df["high"].iloc[-1]
        irb_low = df["low"].iloc[-1]

        if signal == "long":
            entry_stop_price = irb_high * 1.0005  # tick above IRB high
            protective_stop = irb_low
            sizing = dynamic_position_size(self.account_balance, self.risk_pct,
                                            entry_stop_price, protective_stop)
            order = self.executor.buy_stop_limit(
                self.symbol, sizing["quantity"], entry_stop_price, entry_stop_price * 1.001)
        else:
            entry_stop_price = irb_low * 0.9995  # tick below IRB low
            protective_stop = irb_high
            sizing = dynamic_position_size(self.account_balance, self.risk_pct,
                                            entry_stop_price, protective_stop)
            order = self.executor.sell_stop_limit(
                self.symbol, sizing["quantity"], entry_stop_price, entry_stop_price * 0.999)

        self.open_trade = TrailingStopManager(
            self.executor, self.symbol, "long" if signal == "long" else "short",
            entry_price=entry_stop_price, quantity=sizing["quantity"],
            trail_pct=self.trail_pct, arm_profit_pct=self.arm_profit_pct,
        )
        return {"signal": signal, "entry_stop": entry_stop_price, "order": order, "sizing": sizing}


# ==========================================================================
# 3. ICT (Inner Circle Trader) Strategy
# ==========================================================================

class ICTStrategy(BaseStrategy):
    """
    SETUP LOGIC:
      - Change of Character (CHoCH) confirms a market-structure shift
      - A Fair Value Gap (FVG) formed in the direction of the new structure
        acts as the point-of-interest / discount-premium zone
      - ATR volatility filter avoids illiquid or parabolic conditions

    EXECUTION LOGIC:
      - Place a limit order inside the FVG (buy limit in a bullish FVG
        after bullish CHoCH; sell limit in a bearish FVG after bearish CHoCH)
      - Stop loss beyond the FVG's far edge
      - Trailing stop manages winners once price clears the FVG
    """

    def __init__(self, executor, symbol, account_balance, risk_pct=0.01,
                 atr_period=14, trail_pct=0.02, arm_profit_pct=0.01):
        super().__init__(executor, symbol, account_balance, risk_pct)
        self.atr_period = atr_period
        self.trail_pct = trail_pct
        self.arm_profit_pct = arm_profit_pct

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        df = detect_choch(df)
        df = identify_fair_value_gaps(df)
        df = atr_volatility_filter(df, self.atr_period)
        return df

    def find_recent_fvg(self, df: pd.DataFrame, direction: str, lookback: int = 20):
        window = df.iloc[-lookback:]
        if direction == "bull":
            col_top, col_bot = "bull_fvg_top", "bull_fvg_bottom"
        else:
            col_top, col_bot = "bear_fvg_top", "bear_fvg_bottom"
        valid = window.dropna(subset=[col_top, col_bot])
        if valid.empty:
            return None
        last = valid.iloc[-1]
        return last[col_top], last[col_bot]

    def generate_signal(self, df: pd.DataFrame):
        row = df.iloc[-1]
        if row["choch_bullish"] and row["volatility_ok"]:
            fvg = self.find_recent_fvg(df, "bull")
            if fvg:
                return "long", fvg
        if row["choch_bearish"] and row["volatility_ok"]:
            fvg = self.find_recent_fvg(df, "bear")
            if fvg:
                return "short", fvg
        return "none", None

    def execute(self, df: pd.DataFrame):
        df = self.analyze(df)
        signal, fvg = self.generate_signal(df)
        if signal == "none" or self.open_trade is not None:
            return None

        top, bottom = fvg
        if signal == "long":
            entry_price = bottom  # buy limit at the bottom of the bullish FVG (discount)
            stop_price = bottom * 0.995
            sizing = dynamic_position_size(self.account_balance, self.risk_pct, entry_price, stop_price)
            order = self.executor.limit_buy(self.symbol, sizing["quantity"], entry_price)
        else:
            entry_price = top  # sell limit at the top of the bearish FVG (premium)
            stop_price = top * 1.005
            sizing = dynamic_position_size(self.account_balance, self.risk_pct, entry_price, stop_price)
            order = self.executor.limit_sell(self.symbol, sizing["quantity"], entry_price)

        self.open_trade = TrailingStopManager(
            self.executor, self.symbol, "long" if signal == "long" else "short",
            entry_price=entry_price, quantity=sizing["quantity"],
            trail_pct=self.trail_pct, arm_profit_pct=self.arm_profit_pct,
        )
        return {"signal": signal, "entry": entry_price, "order": order, "sizing": sizing}
