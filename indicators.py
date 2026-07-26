"""
indicators.py
Core technical-analysis building blocks shared by all three strategies:
  1. RSI + RSI Divergence Detection
  2. Stochastic Oscillator Crossover
  3. ATR-Based Volatility Filter
  4. Fair Value Gap (FVG) Identification
  5. Change of Character (CHoCH) Logic
  6. Hoffman Overlay System
  7. Hoffman Inventory Retracement Bar (IRB) Setup

All functions take/return pandas DataFrames with at least
['open', 'high', 'low', 'close', 'volume'] columns and a datetime index.
"""

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# 1. RSI + RSI Divergence
# --------------------------------------------------------------------------

def rsi(df: pd.DataFrame, period: int = 14, column: str = "close") -> pd.Series:
    """Classic Wilder RSI."""
    delta = df[column].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi_series = 100 - (100 / (1 + rs))
    return rsi_series.fillna(50)


def _find_swing_points(series: pd.Series, lookback: int = 5):
    """Return indices of local highs and lows using a simple rolling-window check."""
    highs, lows = [], []
    for i in range(lookback, len(series) - lookback):
        window = series.iloc[i - lookback:i + lookback + 1]
        if series.iloc[i] == window.max():
            highs.append(i)
        if series.iloc[i] == window.min():
            lows.append(i)
    return highs, lows


def detect_rsi_divergence(df: pd.DataFrame, rsi_period: int = 14, lookback: int = 5) -> pd.DataFrame:
    """
    Flags bullish and bearish RSI divergence.

    Bullish divergence: price makes a lower low, RSI makes a higher low.
    Bearish divergence: price makes a higher high, RSI makes a lower high.

    Returns the original df with two new boolean columns:
      'bullish_rsi_div', 'bearish_rsi_div'
    """
    out = df.copy()
    out["rsi"] = rsi(out, rsi_period)
    out["bullish_rsi_div"] = False
    out["bearish_rsi_div"] = False

    price_highs, price_lows = _find_swing_points(out["close"], lookback)

    # Bearish: compare consecutive swing highs
    for a, b in zip(price_highs, price_highs[1:]):
        if out["close"].iloc[b] > out["close"].iloc[a] and out["rsi"].iloc[b] < out["rsi"].iloc[a]:
            out.iloc[b, out.columns.get_loc("bearish_rsi_div")] = True

    # Bullish: compare consecutive swing lows
    for a, b in zip(price_lows, price_lows[1:]):
        if out["close"].iloc[b] < out["close"].iloc[a] and out["rsi"].iloc[b] > out["rsi"].iloc[a]:
            out.iloc[b, out.columns.get_loc("bullish_rsi_div")] = True

    return out


# --------------------------------------------------------------------------
# 2. Stochastic Oscillator Crossover
# --------------------------------------------------------------------------

def stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3, smooth_k: int = 3):
    low_min = df["low"].rolling(k_period).min()
    high_max = df["high"].rolling(k_period).max()

    raw_k = 100 * (df["close"] - low_min) / (high_max - low_min).replace(0, np.nan)
    k = raw_k.rolling(smooth_k).mean()
    d = k.rolling(d_period).mean()
    return k.fillna(50), d.fillna(50)


def stochastic_crossover(df: pd.DataFrame, k_period: int = 14, d_period: int = 3,
                          smooth_k: int = 3, oversold: int = 20, overbought: int = 80) -> pd.DataFrame:
    """
    Adds 'stoch_k', 'stoch_d', 'stoch_bull_cross', 'stoch_bear_cross' columns.
    Bull cross = %K crosses above %D while in/near oversold territory.
    Bear cross = %K crosses below %D while in/near overbought territory.
    """
    out = df.copy()
    k, d = stochastic(out, k_period, d_period, smooth_k)
    out["stoch_k"], out["stoch_d"] = k, d

    prev_k, prev_d = k.shift(1), d.shift(1)
    cross_up = (prev_k <= prev_d) & (k > d)
    cross_down = (prev_k >= prev_d) & (k < d)

    out["stoch_bull_cross"] = cross_up & (k < oversold + 15)
    out["stoch_bear_cross"] = cross_down & (k > overbought - 15)
    return out


# --------------------------------------------------------------------------
# 3. ATR-Based Volatility Filter
# --------------------------------------------------------------------------

def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def atr_volatility_filter(df: pd.DataFrame, period: int = 14,
                           low_mult: float = 0.5, high_mult: float = 2.5) -> pd.DataFrame:
    """
    Adds 'atr', 'atr_avg', 'volatility_ok' columns.
    Filters out both dead / choppy markets (ATR too low vs its own average)
    and blow-off / news-spike markets (ATR too high vs its own average).
    """
    out = df.copy()
    out["atr"] = atr(out, period)
    out["atr_avg"] = out["atr"].rolling(period * 3).mean()
    out["volatility_ok"] = (out["atr"] > out["atr_avg"] * low_mult) & (out["atr"] < out["atr_avg"] * high_mult)
    return out


# --------------------------------------------------------------------------
# 4. Fair Value Gap (FVG) Identification  -- ICT concept
# --------------------------------------------------------------------------

def identify_fair_value_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """
    3-candle FVG detection.
    Bullish FVG: low[i] > high[i-2]  -> gap between candle 1 high and candle 3 low.
    Bearish FVG: high[i] < low[i-2].
    Adds 'bull_fvg_top', 'bull_fvg_bottom', 'bear_fvg_top', 'bear_fvg_bottom'
    (NaN when no gap at that index).
    """
    out = df.copy()
    out["bull_fvg_top"] = np.nan
    out["bull_fvg_bottom"] = np.nan
    out["bear_fvg_top"] = np.nan
    out["bear_fvg_bottom"] = np.nan

    highs, lows = out["high"].values, out["low"].values
    for i in range(2, len(out)):
        if lows[i] > highs[i - 2]:
            out.iloc[i, out.columns.get_loc("bull_fvg_bottom")] = highs[i - 2]
            out.iloc[i, out.columns.get_loc("bull_fvg_top")] = lows[i]
        if highs[i] < lows[i - 2]:
            out.iloc[i, out.columns.get_loc("bear_fvg_top")] = lows[i - 2]
            out.iloc[i, out.columns.get_loc("bear_fvg_bottom")] = highs[i]
    return out


# --------------------------------------------------------------------------
# 5. Change of Character (CHoCH) Logic -- ICT / smart-money concept
# --------------------------------------------------------------------------

def detect_choch(df: pd.DataFrame, swing_lookback: int = 5) -> pd.DataFrame:
    """
    Simplified market-structure shift detector.
    Tracks the running sequence of swing highs/lows; flags a CHoCH when
    price breaks the most recent opposite-trend swing point, signalling a
    potential trend-direction change.

    Adds 'choch_bullish', 'choch_bearish' boolean columns.
    """
    out = df.copy()
    out["choch_bullish"] = False
    out["choch_bearish"] = False

    highs_idx, lows_idx = _find_swing_points(out["close"], swing_lookback)
    swing_points = sorted([(i, "H") for i in highs_idx] + [(i, "L") for i in lows_idx])

    trend = None  # 'up' or 'down'
    last_high = last_low = None

    for idx, kind in swing_points:
        price = out["close"].iloc[idx]
        if kind == "H":
            if last_high is not None and trend == "down" and price > last_high:
                out.iloc[idx, out.columns.get_loc("choch_bullish")] = True
                trend = "up"
            last_high = price
            if trend is None:
                trend = "down"
        else:  # "L"
            if last_low is not None and trend == "up" and price < last_low:
                out.iloc[idx, out.columns.get_loc("choch_bearish")] = True
                trend = "down"
            last_low = price
            if trend is None:
                trend = "up"

    return out


# --------------------------------------------------------------------------
# 6. Hoffman Overlay System
# --------------------------------------------------------------------------

def hoffman_overlay(df: pd.DataFrame, fast: int = 5, mid: int = 13, slow: int = 34) -> pd.DataFrame:
    """
    Approximation of the Hoffman "overlay" trend-ribbon: three EMAs plus a
    volatility envelope used to define the prevailing "structural" trend
    and inventory zones.
    Adds 'ema_fast', 'ema_mid', 'ema_slow', 'overlay_trend' ('up'/'down'/'flat').
    """
    out = df.copy()
    out["ema_fast"] = out["close"].ewm(span=fast, adjust=False).mean()
    out["ema_mid"] = out["close"].ewm(span=mid, adjust=False).mean()
    out["ema_slow"] = out["close"].ewm(span=slow, adjust=False).mean()

    conditions = [
        (out["ema_fast"] > out["ema_mid"]) & (out["ema_mid"] > out["ema_slow"]),
        (out["ema_fast"] < out["ema_mid"]) & (out["ema_mid"] < out["ema_slow"]),
    ]
    out["overlay_trend"] = np.select(conditions, ["up", "down"], default="flat")
    return out


# --------------------------------------------------------------------------
# 7. Hoffman Inventory Retracement Bar (IRB) Setup
# --------------------------------------------------------------------------

def hoffman_irb_setup(df: pd.DataFrame, range_shrink_pct: float = 0.6) -> pd.DataFrame:
    """
    An IRB ("inventory retracement bar") is a low-range pullback bar inside
    a prevailing trend, where the market pauses ("digests inventory")
    before continuing. Heuristic definition used here:
      - trend established via hoffman_overlay
      - current bar's range is materially smaller than the prior bar's range
      - current bar's close sits within the prior bar's range (an inside-ish retrace)
    Adds boolean columns 'irb_bullish_setup', 'irb_bearish_setup'.
    """
    out = hoffman_overlay(df)
    bar_range = out["high"] - out["low"]
    prev_range = bar_range.shift(1)
    small_range = bar_range < prev_range * range_shrink_pct
    inside_prior = (out["close"] < out["high"].shift(1)) & (out["close"] > out["low"].shift(1))

    out["irb_bullish_setup"] = (out["overlay_trend"] == "up") & small_range & inside_prior
    out["irb_bearish_setup"] = (out["overlay_trend"] == "down") & small_range & inside_prior
    return out
