#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 QUANT BOT - Single-file Quantitative Crypto Trading System for Termux/Android
================================================================================

WHAT THIS IS
------------
A self-contained Python 3 trading research tool that:
  1. Downloads OHLCV market data from crypto exchanges via CCXT
  2. Runs multiple technical strategies (EMA, RSI, MACD, Bollinger, ATR, trend)
     and combines them into one statistical "score"
  3. Trains a lightweight scikit-learn model on engineered features (this
     AI/ML module is a required, always-on part of the pipeline, not optional)
  4. Backtests the strategy on historical data (fees, drawdown, Sharpe, win rate)
  5. Applies risk management (stop loss / take profit / trailing stop / daily
     loss limit / position sizing)
  6. Runs in PAPER trading mode by default, with an explicit, guarded path to
     LIVE trading using API keys from environment variables only
  7. Exposes all of the above through a simple numbered CLI menu

TERMUX INSTALLATION (run these in Termux before using this script)
--------------------------------------------------------------------
    pkg update -y && pkg upgrade -y
    pkg install -y python python-pip clang libzmq rust
    pip install --upgrade pip
    pip install ccxt pandas numpy scikit-learn joblib python-dotenv

    # scikit-learn / joblib are REQUIRED (the AI/ML module is mandatory, not
    # optional). If the build fails on an older Android device, install the
    # native toolchain first (clang, rust) and retry:
    #     pkg install -y clang libzmq rust
    #     pip install scikit-learn joblib

RUNNING
-------
    python quant_bot.py

SECURITY / FINANCIAL RISK WARNING
----------------------------------
  * This tool is for education and research. It is NOT financial advice.
  * Trading crypto assets is highly risky and you can lose all of your money.
  * Never hardcode API keys in this file. Use environment variables or a
    ".env" file (see EnvConfig below). Keep keys with "trade" permission only
    if you truly intend to trade live, and NEVER enable "withdraw" permission.
  * LIVE mode is disabled unless you explicitly opt in and type a typed
    confirmation phrase. Paper trading is the default and recommended mode.
================================================================================
"""

import os
import sys
import json
import time
import math
import random
import logging
import warnings
from datetime import datetime, timezone
from dataclasses import dataclass, field, asdict

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# GRACEFUL OPTIONAL-DEPENDENCY HANDLING
# Every third-party package is imported defensively so the script still
# starts (and tells the user what's missing / how to fix it) even on a
# minimal Termux install.
# --------------------------------------------------------------------------
MISSING_PACKAGES = []

try:
    import numpy as np
except ImportError:
    np = None
    MISSING_PACKAGES.append("numpy")

try:
    import pandas as pd
except ImportError:
    pd = None
    MISSING_PACKAGES.append("pandas")

try:
    import ccxt
except ImportError:
    ccxt = None
    MISSING_PACKAGES.append("ccxt")

try:
    from dotenv import load_dotenv
    load_dotenv()  # load a local ".env" file into os.environ if present
except ImportError:
    pass  # .env support is optional; plain env vars still work

# scikit-learn / joblib are REQUIRED (the AI/ML module is not optional).
# If they're missing, print install instructions and exit immediately,
# the same way we'd fail hard on a missing pandas/numpy.
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    import joblib
except ImportError:
    print("[FATAL] This bot requires scikit-learn and joblib (the AI/ML module is mandatory).")
    print("Install with: pip install scikit-learn joblib")
    print("On Termux, if the build fails, first run: pkg install -y clang libzmq rust")
    sys.exit(1)

# --------------------------------------------------------------------------
# LOGGING
# --------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("quant_bot")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quant_bot_data")
os.makedirs(DATA_DIR, exist_ok=True)
MODEL_PATH = os.path.join(DATA_DIR, "ml_model.joblib")
SCALER_PATH = os.path.join(DATA_DIR, "ml_scaler.joblib")
TRADE_LOG_PATH = os.path.join(DATA_DIR, "trade_log.json")


def require(*package_names):
    """Abort a specific menu action (not the whole program) if a required
    optional package is missing, printing a friendly install hint."""
    missing = [p for p in package_names if p in MISSING_PACKAGES]
    if missing:
        print(f"\n[!] This feature needs: {', '.join(missing)}")
        print("    Install with: pip install " +
              " ".join(m.split(" ")[0] for m in missing))
        return False
    return True


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================

@dataclass
class EnvConfig:
    """Reads secrets ONLY from environment variables / a .env file.
    Never hardcode keys in this script."""
    exchange_id: str = os.getenv("QB_EXCHANGE", "binance")
    api_key: str = os.getenv("QB_API_KEY", "")
    api_secret: str = os.getenv("QB_API_SECRET", "")
    api_password: str = os.getenv("QB_API_PASSWORD", "")  # some exchanges need this
    live_confirm_phrase: str = "I ACCEPT THE RISK"

    def has_keys(self) -> bool:
        return bool(self.api_key and self.api_secret)


@dataclass
class RiskConfig:
    """All risk-management knobs live here so they are easy to audit/tune."""
    risk_per_trade_pct: float = 1.0      # % of equity risked per trade
    stop_loss_pct: float = 2.0           # hard stop loss, % from entry
    take_profit_pct: float = 4.0         # take profit target, % from entry
    trailing_stop_pct: float = 1.5       # trailing stop distance, % from peak
    max_daily_loss_pct: float = 5.0      # halt trading after losing this much in a day
    fee_pct: float = 0.1                 # taker fee assumption, % per side


@dataclass
class StrategyConfig:
    ema_fast: int = 12
    ema_slow: int = 26
    rsi_period: int = 14
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    atr_period: int = 14
    atr_min_pct: float = 0.05            # ignore signals during ultra-low volatility


# ==============================================================================
# 2. DATA ENGINE  (CCXT wrapper with retry / rate-limit protection)
# ==============================================================================

class DataEngine:
    """Handles all communication with the exchange via CCXT.

    Responsibilities:
      - build an exchange connection (public data only, unless keys supplied)
      - fetch OHLCV history with retries + exponential backoff on rate limits
      - cache data to disk as CSV so repeated runs don't hammer the API
    """

    def __init__(self, exchange_id: str = "binance", api_key: str = "", api_secret: str = ""):
        self.exchange_id = exchange_id
        self.exchange = None
        if ccxt is None:
            return
        try:
            klass = getattr(ccxt, exchange_id)
            params = {"enableRateLimit": True}  # built-in ccxt throttle
            if api_key and api_secret:
                params.update({"apiKey": api_key, "secret": api_secret})
            self.exchange = klass(params)
        except AttributeError:
            log.error(f"Exchange '{exchange_id}' not found in ccxt.")
        except Exception as e:
            log.error(f"Could not initialize exchange: {e}")

    def _cache_path(self, symbol: str, timeframe: str) -> str:
        safe_symbol = symbol.replace("/", "_")
        return os.path.join(DATA_DIR, f"{self.exchange_id}_{safe_symbol}_{timeframe}.csv")

    def fetch_ohlcv(self, symbol="BTC/USDT", timeframe="1h", limit=500, max_retries=5):
        """Fetch OHLCV candles with retry + exponential backoff for rate limits
        and transient network errors. Returns a pandas DataFrame or None."""
        if pd is None:
            log.error("pandas is required for data handling.")
            return None
        if self.exchange is None:
            log.error("No exchange connection available (ccxt missing or failed to init).")
            return None

        backoff = 1.0
        for attempt in range(1, max_retries + 1):
            try:
                raw = self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
                if not raw:
                    log.warning("Empty OHLCV response from exchange.")
                    return None
                df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
                df.set_index("timestamp", inplace=True)
                self._save_cache(df, symbol, timeframe)
                return df
            except ccxt.RateLimitExceeded if ccxt else Exception as e:
                log.warning(f"Rate limit hit (attempt {attempt}/{max_retries}). Backing off {backoff:.1f}s")
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)
            except (ccxt.NetworkError, ccxt.ExchangeError) if ccxt else Exception as e:
                log.warning(f"Exchange/network error (attempt {attempt}/{max_retries}): {e}")
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)
            except Exception as e:
                log.error(f"Unexpected error fetching OHLCV: {e}")
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)

        log.error("Failed to fetch OHLCV after retries. Trying cached data instead.")
        return self._load_cache(symbol, timeframe)

    def _save_cache(self, df, symbol, timeframe):
        try:
            df.to_csv(self._cache_path(symbol, timeframe))
        except Exception as e:
            log.warning(f"Could not write cache: {e}")

    def _load_cache(self, symbol, timeframe):
        path = self._cache_path(symbol, timeframe)
        if os.path.exists(path) and pd is not None:
            try:
                df = pd.read_csv(path, index_col="timestamp", parse_dates=True)
                log.info(f"Loaded cached data from {path}")
                return df
            except Exception as e:
                log.error(f"Failed to read cache: {e}")
        return None


# ==============================================================================
# 3. TECHNICAL INDICATORS (pure pandas/numpy, no heavy TA-lib dependency
#    so this stays light enough for a phone)
# ==============================================================================

class Indicators:
    @staticmethod
    def ema(series, period):
        return series.ewm(span=period, adjust=False).mean()

    @staticmethod
    def rsi(series, period=14):
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(period).mean()
        avg_loss = loss.rolling(period).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50)

    @staticmethod
    def macd(series, fast=12, slow=26, signal=9):
        ema_fast = Indicators.ema(series, fast)
        ema_slow = Indicators.ema(series, slow)
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram

    @staticmethod
    def bollinger(series, period=20, num_std=2.0):
        mid = series.rolling(period).mean()
        std = series.rolling(period).std()
        upper = mid + num_std * std
        lower = mid - num_std * std
        return upper, mid, lower

    @staticmethod
    def atr(df, period=14):
        high, low, close = df["high"], df["low"], df["close"]
        prev_close = close.shift(1)
        tr = pd.concat([
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ], axis=1).max(axis=1)
        return tr.rolling(period).mean()

    @staticmethod
    def trend(series, window=50):
        """Simple trend detector: slope sign of a rolling linear fit."""
        def slope(y):
            x = np.arange(len(y))
            if np.isnan(y).any():
                return 0.0
            return np.polyfit(x, y, 1)[0]
        return series.rolling(window).apply(slope, raw=True)


# ==============================================================================
# 4. QUANT STRATEGY ENGINE
#    Each strategy emits a signal in [-1, 0, +1] (sell / neutral / buy).
#    A weighted statistical score combines them into one final decision.
# ==============================================================================

class StrategyEngine:
    def __init__(self, cfg: StrategyConfig = None):
        self.cfg = cfg or StrategyConfig()

    def compute_indicators(self, df):
        """Attach all indicator columns to a copy of the OHLCV dataframe."""
        cfg = self.cfg
        out = df.copy()
        out["ema_fast"] = Indicators.ema(out["close"], cfg.ema_fast)
        out["ema_slow"] = Indicators.ema(out["close"], cfg.ema_slow)
        out["rsi"] = Indicators.rsi(out["close"], cfg.rsi_period)
        macd_line, signal_line, hist = Indicators.macd(
            out["close"], cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
        out["macd"] = macd_line
        out["macd_signal"] = signal_line
        out["macd_hist"] = hist
        upper, mid, lower = Indicators.bollinger(out["close"], cfg.bb_period, cfg.bb_std)
        out["bb_upper"] = upper
        out["bb_mid"] = mid
        out["bb_lower"] = lower
        out["atr"] = Indicators.atr(out, cfg.atr_period)
        out["atr_pct"] = out["atr"] / out["close"] * 100
        out["trend_slope"] = Indicators.trend(out["close"], window=50)
        return out

    def signal_ema_crossover(self, row, prev):
        if prev["ema_fast"] <= prev["ema_slow"] and row["ema_fast"] > row["ema_slow"]:
            return 1
        if prev["ema_fast"] >= prev["ema_slow"] and row["ema_fast"] < row["ema_slow"]:
            return -1
        return 0

    def signal_rsi(self, row):
        if row["rsi"] < self.cfg.rsi_oversold:
            return 1
        if row["rsi"] > self.cfg.rsi_overbought:
            return -1
        return 0

    def signal_macd(self, row, prev):
        if prev["macd"] <= prev["macd_signal"] and row["macd"] > row["macd_signal"]:
            return 1
        if prev["macd"] >= prev["macd_signal"] and row["macd"] < row["macd_signal"]:
            return -1
        return 0

    def signal_bollinger(self, row):
        if row["close"] <= row["bb_lower"]:
            return 1   # oversold vs. band -> potential bounce
        if row["close"] >= row["bb_upper"]:
            return -1  # overbought vs. band -> potential pullback
        return 0

    def signal_trend(self, row):
        if row["trend_slope"] > 0:
            return 1
        if row["trend_slope"] < 0:
            return -1
        return 0

    def atr_filter_ok(self, row):
        """Volatility filter: skip trading if ATR% is too low (choppy/dead market)."""
        return bool(row["atr_pct"] >= self.cfg.atr_min_pct)

    def score_row(self, row, prev, weights=None):
        """Combine all sub-signals into one weighted statistical score in [-1, 1]."""
        weights = weights or {
            "ema": 0.25, "rsi": 0.2, "macd": 0.25, "bb": 0.15, "trend": 0.15
        }
        signals = {
            "ema": self.signal_ema_crossover(row, prev),
            "rsi": self.signal_rsi(row),
            "macd": self.signal_macd(row, prev),
            "bb": self.signal_bollinger(row),
            "trend": self.signal_trend(row),
        }
        score = sum(signals[k] * weights[k] for k in signals)
        if not self.atr_filter_ok(row):
            score *= 0.25  # heavily dampen signals in ultra-low volatility
        return score, signals

    def generate_signals(self, df):
        """Run the full pipeline over a dataframe, returning it with a 'score'
        and a 'decision' column ('BUY' / 'SELL' / 'HOLD')."""
        ind = self.compute_indicators(df).dropna().reset_index()
        scores, decisions = [], []
        for i in range(len(ind)):
            if i == 0:
                scores.append(0.0)
                decisions.append("HOLD")
                continue
            row, prev = ind.iloc[i], ind.iloc[i - 1]
            score, _ = self.score_row(row, prev)
            scores.append(score)
            if score >= 0.35:
                decisions.append("BUY")
            elif score <= -0.35:
                decisions.append("SELL")
            else:
                decisions.append("HOLD")
        ind["score"] = scores
        ind["decision"] = decisions
        return ind.set_index("timestamp")


# ==============================================================================
# 5. AI / ML MODULE (lightweight, scikit-learn based, REQUIRED — not optional)
#    Every backtest and every paper/live trading decision consults this
#    module's prediction alongside the technical strategy score.
# ==============================================================================

class MLModule:
    """Trains a small RandomForest to predict next-bar direction from
    engineered features. Kept lightweight (shallow trees, few features)
    to stay usable on low-RAM Android devices."""

    FEATURE_COLS = ["return_1", "volatility_10", "ma_ratio", "rsi", "volume_change"]

    def __init__(self):
        self.model = None
        self.scaler = None

    @staticmethod
    def engineer_features(df):
        """Build a feature matrix from raw OHLCV data."""
        feat = pd.DataFrame(index=df.index)
        feat["return_1"] = df["close"].pct_change(1)
        feat["volatility_10"] = df["close"].pct_change().rolling(10).std()
        feat["ma_ratio"] = df["close"] / df["close"].rolling(20).mean()
        feat["rsi"] = Indicators.rsi(df["close"], 14)
        feat["volume_change"] = df["volume"].pct_change()
        # label: did price go up over the next bar?
        feat["target"] = (df["close"].shift(-1) > df["close"]).astype(int)
        return feat.dropna()

    def train(self, df, test_size=0.2):
        feat = self.engineer_features(df)
        if len(feat) < 50:
            log.error("Not enough data to train a model (need 50+ clean rows).")
            return None

        X = feat[self.FEATURE_COLS].values
        y = feat["target"].values
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=False)  # keep time order (no leakage)

        self.scaler = StandardScaler()
        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s = self.scaler.transform(X_test)

        # Shallow, small forest: cheap to train/run on a phone CPU
        self.model = RandomForestClassifier(
            n_estimators=60, max_depth=5, min_samples_leaf=10,
            random_state=42, n_jobs=1
        )
        self.model.fit(X_train_s, y_train)
        acc = self.model.score(X_test_s, y_test)
        log.info(f"ML model trained. Hold-out accuracy: {acc:.3f} (n_train={len(X_train)}, n_test={len(X_test)})")

        joblib.dump(self.model, MODEL_PATH)
        joblib.dump(self.scaler, SCALER_PATH)
        log.info(f"Model saved to {MODEL_PATH}")
        return acc

    def load(self):
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            self.model = joblib.load(MODEL_PATH)
            self.scaler = joblib.load(SCALER_PATH)
            return True
        return False

    def predict_last(self, df):
        """Predict probability of the next bar being up, using the most
        recent row of engineered features."""
        if self.model is None and not self.load():
            return None
        feat = self.engineer_features(df)
        if feat.empty:
            return None
        x = feat[self.FEATURE_COLS].iloc[[-1]].values
        x_s = self.scaler.transform(x)
        proba_up = self.model.predict_proba(x_s)[0][1]
        return float(proba_up)

    def predict_series(self, df):
        """Predict P(up) for every row that has valid engineered features.
        Used by the backtester so the AI/ML module confirms (or vetoes)
        every technical signal across the whole run, not just the latest bar.
        Returns a pandas Series indexed like `df`, or None if unavailable."""
        if self.model is None and not self.load():
            return None
        feat = self.engineer_features(df)
        if feat.empty:
            return None
        X = feat[self.FEATURE_COLS].values
        X_s = self.scaler.transform(X)
        proba_up = self.model.predict_proba(X_s)[:, 1]
        return pd.Series(proba_up, index=feat.index, name="ml_proba_up")

    def ensure_ready(self, df):
        """Guarantee the ML module is trained/loaded before it's used.
        The AI/ML module is a required part of the pipeline: if no saved
        model exists yet, train one on the spot from the data at hand."""
        if self.load():
            return True
        log.info("No saved ML model found — training one now (AI/ML module is required).")
        acc = self.train(df)
        return acc is not None


# ==============================================================================
# 6. RISK MANAGEMENT
# ==============================================================================

class RiskManager:
    """Owns stop loss / take profit / trailing stop / position sizing /
    daily loss limit logic. Kept separate from strategy logic so risk rules
    are easy to audit independently of signal generation."""

    def __init__(self, cfg: RiskConfig = None):
        self.cfg = cfg or RiskConfig()
        self.daily_loss = 0.0
        self.daily_loss_date = datetime.now(timezone.utc).date()

    def _reset_daily_if_needed(self):
        today = datetime.now(timezone.utc).date()
        if today != self.daily_loss_date:
            self.daily_loss_date = today
            self.daily_loss = 0.0

    def daily_limit_hit(self, equity):
        self._reset_daily_if_needed()
        return self.daily_loss >= equity * (self.cfg.max_daily_loss_pct / 100)

    def record_pnl(self, pnl):
        self._reset_daily_if_needed()
        if pnl < 0:
            self.daily_loss += abs(pnl)

    def position_size(self, equity, entry_price):
        """Position size such that a full stop-loss hit only costs
        `risk_per_trade_pct` of equity. Classic fixed-fractional sizing."""
        risk_amount = equity * (self.cfg.risk_per_trade_pct / 100)
        stop_distance = entry_price * (self.cfg.stop_loss_pct / 100)
        if stop_distance <= 0:
            return 0.0
        size = risk_amount / stop_distance
        max_affordable = equity / entry_price
        return min(size, max_affordable)

    def stop_loss_price(self, entry_price, side="long"):
        pct = self.cfg.stop_loss_pct / 100
        return entry_price * (1 - pct) if side == "long" else entry_price * (1 + pct)

    def take_profit_price(self, entry_price, side="long"):
        pct = self.cfg.take_profit_pct / 100
        return entry_price * (1 + pct) if side == "long" else entry_price * (1 - pct)

    def update_trailing_stop(self, peak_price, current_price, trailing_price, side="long"):
        """Ratchets the trailing stop up (long) as price makes new highs,
        never letting it move backwards."""
        pct = self.cfg.trailing_stop_pct / 100
        if side == "long":
            new_peak = max(peak_price, current_price)
            candidate = new_peak * (1 - pct)
            new_trailing = max(trailing_price, candidate)
            return new_peak, new_trailing
        else:
            new_peak = min(peak_price, current_price)
            candidate = new_peak * (1 + pct)
            new_trailing = min(trailing_price, candidate)
            return new_peak, new_trailing


# ==============================================================================
# 7. BACKTESTER
# ==============================================================================

class Backtester:
    """Bar-by-bar simulation using the StrategyEngine's decisions, applying
    fees, stop loss / take profit / trailing stop, and computing standard
    performance metrics."""

    def __init__(self, strategy: StrategyEngine, risk: RiskConfig, starting_balance=1000.0,
                 ml: "MLModule" = None, ml_buy_threshold: float = 0.5):
        self.strategy = strategy
        self.risk_cfg = risk
        self.starting_balance = starting_balance
        self.ml = ml  # AI/ML module — required, not optional; see CLI wiring
        self.ml_buy_threshold = ml_buy_threshold

    def run(self, df):
        signals = self.strategy.generate_signals(df)

        # AI/ML confirmation: the model's P(up) must clear the threshold for
        # a technical BUY signal to actually be taken. This makes the ML
        # module a mandatory gate on entries, not just an informational note.
        ml_proba = None
        if self.ml is not None:
            self.ml.ensure_ready(df)
            ml_proba = self.ml.predict_series(df)
            if ml_proba is not None:
                signals["ml_proba_up"] = ml_proba.reindex(signals.index)

        equity = self.starting_balance
        position = None  # dict: entry, size, stop, take_profit, trail_peak, trail_stop
        equity_curve = []
        trades = []
        fee = self.risk_cfg.fee_pct / 100
        risk_mgr = RiskManager(self.risk_cfg)

        for ts, row in signals.iterrows():
            price = row["close"]

            # manage open position first: check exits
            if position is not None:
                position["trail_peak"], position["trail_stop"] = risk_mgr.update_trailing_stop(
                    position["trail_peak"], price, position["trail_stop"], side="long")

                exit_price = None
                reason = None
                if price <= position["stop"]:
                    exit_price, reason = position["stop"], "stop_loss"
                elif price >= position["take_profit"]:
                    exit_price, reason = position["take_profit"], "take_profit"
                elif price <= position["trail_stop"] and price > position["stop"]:
                    exit_price, reason = position["trail_stop"], "trailing_stop"
                elif row["decision"] == "SELL":
                    exit_price, reason = price, "signal_exit"

                if exit_price is not None:
                    gross = (exit_price - position["entry"]) * position["size"]
                    fees_paid = (position["entry"] + exit_price) * position["size"] * fee
                    pnl = gross - fees_paid
                    equity += pnl
                    risk_mgr.record_pnl(pnl)
                    trades.append({
                        "entry_time": position["entry_time"], "exit_time": ts,
                        "entry": position["entry"], "exit": exit_price,
                        "size": position["size"], "pnl": pnl, "reason": reason,
                    })
                    position = None

            # consider new entry — technical BUY signal AND AI/ML confirmation
            ml_ok = True
            if "ml_proba_up" in signals.columns:
                proba = row.get("ml_proba_up", float("nan"))
                ml_ok = (not pd.isna(proba)) and (proba >= self.ml_buy_threshold)
            if position is None and row["decision"] == "BUY" and ml_ok and not risk_mgr.daily_limit_hit(equity):
                size = risk_mgr.position_size(equity, price)
                if size > 0:
                    position = {
                        "entry": price, "entry_time": ts, "size": size,
                        "stop": risk_mgr.stop_loss_price(price),
                        "take_profit": risk_mgr.take_profit_price(price),
                        "trail_peak": price,
                        "trail_stop": risk_mgr.stop_loss_price(price),
                    }
                    equity -= price * size * fee  # entry fee

            # mark-to-market equity for the curve
            mtm = equity
            if position is not None:
                mtm += (price - position["entry"]) * position["size"]
            equity_curve.append(mtm)

        return self._summarize(equity_curve, trades)

    def _summarize(self, equity_curve, trades):
        if pd is None or not equity_curve:
            return {"error": "No data / pandas unavailable"}
        curve = pd.Series(equity_curve)
        returns = curve.pct_change().dropna()

        final_equity = curve.iloc[-1]
        total_return_pct = (final_equity / self.starting_balance - 1) * 100

        wins = [t for t in trades if t["pnl"] > 0]
        win_rate = (len(wins) / len(trades) * 100) if trades else 0.0

        running_max = curve.cummax()
        drawdown = (curve - running_max) / running_max
        max_drawdown_pct = drawdown.min() * 100 if len(drawdown) else 0.0

        # Sharpe ratio (annualized, assuming per-bar returns; not risk-free-adjusted)
        if returns.std() > 0:
            sharpe = (returns.mean() / returns.std()) * math.sqrt(252)
        else:
            sharpe = 0.0

        return {
            "starting_balance": self.starting_balance,
            "final_equity": round(final_equity, 2),
            "total_return_pct": round(total_return_pct, 2),
            "num_trades": len(trades),
            "win_rate_pct": round(win_rate, 2),
            "max_drawdown_pct": round(max_drawdown_pct, 2),
            "sharpe_ratio": round(sharpe, 2),
            "trades": trades,
        }


# ==============================================================================
# 8. TRADING ENGINE (paper + live)
# ==============================================================================

class TradingEngine:
    """Drives paper or live trading loops using the strategy + risk manager.
    LIVE mode requires explicit opt-in and typed confirmation; it is never
    triggered accidentally.

    The AI/ML module is a REQUIRED gate here, not an optional add-on: a
    technical BUY signal is only acted on if the ML model's P(up) also
    clears `ml_buy_threshold`. If no trained model exists yet, one is
    trained automatically on the fetched data before trading begins."""

    def __init__(self, data_engine: DataEngine, strategy: StrategyEngine,
                 risk_cfg: RiskConfig, env_cfg: EnvConfig, ml: MLModule,
                 ml_buy_threshold: float = 0.5):
        self.data_engine = data_engine
        self.strategy = strategy
        self.risk_mgr = RiskManager(risk_cfg)
        self.env_cfg = env_cfg
        self.ml = ml
        self.ml_buy_threshold = ml_buy_threshold
        self.equity = 1000.0
        self.position = None

    def _log_trade(self, record):
        try:
            history = []
            if os.path.exists(TRADE_LOG_PATH):
                with open(TRADE_LOG_PATH, "r") as f:
                    history = json.load(f)
            history.append(record)
            with open(TRADE_LOG_PATH, "w") as f:
                json.dump(history, f, indent=2, default=str)
        except Exception as e:
            log.warning(f"Could not write trade log: {e}")

    def paper_trade(self, symbol="BTC/USDT", timeframe="1h", iterations=5, poll_seconds=5):
        """Simulated live loop: fetches the latest data, decides, and 'fills'
        trades against real market prices without risking real money."""
        print("\n=== PAPER TRADING MODE (simulated, no real orders) ===")
        # AI/ML module is required: make sure a model exists before we start.
        self.ml.ensure_ready(self.data_engine.fetch_ohlcv(symbol, timeframe, limit=500))

        for i in range(iterations):
            df = self.data_engine.fetch_ohlcv(symbol, timeframe, limit=200)
            if df is None or len(df) < 60:
                log.error("Insufficient data to trade; skipping cycle.")
                time.sleep(poll_seconds)
                continue

            signals = self.strategy.generate_signals(df)
            last = signals.iloc[-1]
            price = last["close"]
            decision = last["decision"]

            # AI/ML confirmation is mandatory for BUY entries, not optional.
            proba = self.ml.predict_last(df)
            ml_ok = proba is not None and proba >= self.ml_buy_threshold
            ml_note = f" | ML P(up)={proba:.2f}" if proba is not None else " | ML unavailable this cycle"

            print(f"[{i+1}/{iterations}] {symbol} @ {price:.2f} -> {decision} "
                  f"(score={last['score']:.2f}){ml_note}")

            if self.position is None and decision == "BUY" and ml_ok and not self.risk_mgr.daily_limit_hit(self.equity):
                size = self.risk_mgr.position_size(self.equity, price)
                self.position = {
                    "entry": price, "size": size,
                    "stop": self.risk_mgr.stop_loss_price(price),
                    "take_profit": self.risk_mgr.take_profit_price(price),
                    "trail_peak": price, "trail_stop": self.risk_mgr.stop_loss_price(price),
                }
                print(f"  -> PAPER BUY {size:.6f} {symbol} @ {price:.2f}")
            elif self.position is not None:
                pos = self.position
                pos["trail_peak"], pos["trail_stop"] = self.risk_mgr.update_trailing_stop(
                    pos["trail_peak"], price, pos["trail_stop"])
                exit_price, reason = None, None
                if price <= pos["stop"]:
                    exit_price, reason = pos["stop"], "stop_loss"
                elif price >= pos["take_profit"]:
                    exit_price, reason = pos["take_profit"], "take_profit"
                elif price <= pos["trail_stop"]:
                    exit_price, reason = pos["trail_stop"], "trailing_stop"
                elif decision == "SELL":
                    exit_price, reason = price, "signal_exit"
                if exit_price:
                    pnl = (exit_price - pos["entry"]) * pos["size"]
                    self.equity += pnl
                    self.risk_mgr.record_pnl(pnl)
                    print(f"  -> PAPER SELL @ {exit_price:.2f} ({reason}) PnL={pnl:.2f} Equity={self.equity:.2f}")
                    self._log_trade({"time": str(datetime.now()), "symbol": symbol,
                                      "entry": pos["entry"], "exit": exit_price,
                                      "pnl": pnl, "reason": reason})
                    self.position = None

            time.sleep(poll_seconds)
        print(f"\nPaper trading session ended. Equity: {self.equity:.2f}")

    def live_trade(self, symbol="BTC/USDT", timeframe="1h"):
        """Real order execution. Guarded by:
          1) presence of API keys via environment variables
          2) an explicit typed confirmation phrase
        """
        print("\n" + "!" * 70)
        print("  LIVE TRADING MODE — THIS WILL USE REAL MONEY IF CONFIRMED")
        print("  Trading crypto is highly risky. You can lose your entire balance.")
        print("!" * 70)

        if not self.env_cfg.has_keys():
            print("\n[!] No API keys found in environment variables.")
            print("    Set them first, e.g.:")
            print("      export QB_API_KEY='your_key'")
            print("      export QB_API_SECRET='your_secret'")
            return

        confirm = input(
            f"\nType exactly '{self.env_cfg.live_confirm_phrase}' to proceed, "
            f"or anything else to cancel: "
        )
        if confirm.strip() != self.env_cfg.live_confirm_phrase:
            print("Live trading cancelled.")
            return

        if not require("ccxt"):
            return
        exchange = self.data_engine.exchange
        if exchange is None or not (exchange.apiKey and exchange.secret):
            print("[!] Exchange connection is missing authenticated credentials.")
            return

        df = self.data_engine.fetch_ohlcv(symbol, timeframe, limit=200)
        if df is None:
            print("[!] Could not fetch data; aborting live trade attempt.")
            return
        signals = self.strategy.generate_signals(df)
        last = signals.iloc[-1]
        decision = last["decision"]
        price = last["close"]

        # AI/ML confirmation is mandatory here too: even a technical BUY
        # signal will not proceed to a live order unless the model agrees.
        self.ml.ensure_ready(df)
        proba = self.ml.predict_last(df)
        print(f"Latest decision for {symbol}: {decision} @ {price:.2f} "
              f"| ML P(up)={proba:.2f}" if proba is not None else
              f"Latest decision for {symbol}: {decision} @ {price:.2f} | ML unavailable")

        if decision != "BUY":
            print("No BUY signal right now; no order placed.")
            return
        if proba is None or proba < self.ml_buy_threshold:
            print("AI/ML module does not confirm this signal; no order placed.")
            return

        try:
            balance = exchange.fetch_balance()
            quote_ccy = symbol.split("/")[1]
            equity = balance.get(quote_ccy, {}).get("free", 0)
            size = self.risk_mgr.position_size(equity, price)
            if size <= 0:
                print("Calculated position size is 0; no order placed.")
                return
            print(f"About to place a MARKET BUY for {size:.6f} {symbol} (~{size*price:.2f} {quote_ccy})")
            final_ok = input("Type 'CONFIRM' to actually send this order: ")
            if final_ok.strip() == "CONFIRM":
                order = exchange.create_market_buy_order(symbol, size)
                print("Order submitted:", order.get("id", order))
                self._log_trade({"time": str(datetime.now()), "symbol": symbol,
                                  "side": "buy", "size": size, "price": price, "live": True})
            else:
                print("Order not confirmed; cancelled.")
        except Exception as e:
            log.error(f"Live order failed: {e}")


# ==============================================================================
# 9. CLI INTERFACE
# ==============================================================================

BANNER = r"""
 ___  _   _   _   _   _  _____   ____   ___ _____
/ _ \| | | | / \ | \ | ||_   _| | __ ) / _ \_   _|
| | | | | | |/ _ \|  \| |  | |   |  _ \| | | || |
| |_| | |_| / ___ \ |\  |  | |   | |_) | |_| || |
\__\_\\___/_/   \_\_| \_|  |_|   |____/ \___/ |_|

  Single-file Quant Trading System (paper mode by default)
"""


class CLI:
    def __init__(self):
        self.env_cfg = EnvConfig()
        self.strategy_cfg = StrategyConfig()
        self.risk_cfg = RiskConfig()
        self.data_engine = DataEngine(self.env_cfg.exchange_id, self.env_cfg.api_key, self.env_cfg.api_secret)
        self.strategy = StrategyEngine(self.strategy_cfg)
        self.ml = MLModule()
        self.last_df = None
        self.last_symbol = "BTC/USDT"
        self.last_timeframe = "1h"

    def menu(self):
        print(BANNER)
        print("Exchange:", self.env_cfg.exchange_id,
              "| API keys set:", self.env_cfg.has_keys())
        if MISSING_PACKAGES:
            print(f"[!] Missing optional packages: {', '.join(MISSING_PACKAGES)} "
                  f"(some menu options will be unavailable)")
        print("""
1. Download market data
2. Run backtest
3. Train AI model
4. Paper trade
5. Live trade
6. Show performance report
0. Exit
""")

    def prompt_symbol_timeframe(self):
        symbol = input(f"Symbol [{self.last_symbol}]: ").strip() or self.last_symbol
        timeframe = input(f"Timeframe (1m/5m/15m/1h/4h/1d) [{self.last_timeframe}]: ").strip() or self.last_timeframe
        self.last_symbol, self.last_timeframe = symbol, timeframe
        return symbol, timeframe

    def action_download(self):
        if not require("ccxt", "pandas"):
            return
        symbol, timeframe = self.prompt_symbol_timeframe()
        limit = input("How many candles? [500]: ").strip()
        limit = int(limit) if limit.isdigit() else 500
        df = self.data_engine.fetch_ohlcv(symbol, timeframe, limit=limit)
        if df is not None:
            self.last_df = df
            print(f"\nDownloaded {len(df)} candles for {symbol} ({timeframe}).")
            print(df.tail(5))
        else:
            print("Download failed. Check symbol/timeframe/network and try again.")

    def action_backtest(self):
        if not require("pandas", "numpy"):
            return
        if self.last_df is None:
            print("No data loaded yet — downloading default BTC/USDT 1h data first.")
            self.last_df = self.data_engine.fetch_ohlcv(self.last_symbol, self.last_timeframe, limit=500)
        if self.last_df is None:
            print("Could not obtain data for backtest.")
            return
        start_balance = input("Starting balance [1000]: ").strip()
        start_balance = float(start_balance) if start_balance else 1000.0
        bt = Backtester(self.strategy, self.risk_cfg, starting_balance=start_balance, ml=self.ml)
        results = bt.run(self.last_df)
        self._print_backtest_report(results)

    def _print_backtest_report(self, r):
        if "error" in r:
            print("Backtest error:", r["error"])
            return
        print("\n--- BACKTEST REPORT ---")
        print(f"Starting balance : {r['starting_balance']:.2f}")
        print(f"Final equity     : {r['final_equity']:.2f}")
        print(f"Total return     : {r['total_return_pct']:.2f}%")
        print(f"Number of trades : {r['num_trades']}")
        print(f"Win rate         : {r['win_rate_pct']:.2f}%")
        print(f"Max drawdown     : {r['max_drawdown_pct']:.2f}%")
        print(f"Sharpe ratio     : {r['sharpe_ratio']:.2f}")
        with open(os.path.join(DATA_DIR, "last_backtest_report.json"), "w") as f:
            json.dump(r, f, indent=2, default=str)

    def action_train_ml(self):
        if not require("pandas", "numpy"):
            return
        if self.last_df is None:
            print("No data loaded — downloading default BTC/USDT 1h data first.")
            self.last_df = self.data_engine.fetch_ohlcv(self.last_symbol, self.last_timeframe, limit=1000)
        if self.last_df is None:
            print("Could not obtain data for training.")
            return
        acc = self.ml.train(self.last_df)
        if acc is not None:
            print(f"Model trained. Hold-out accuracy: {acc:.3f}")

    def action_paper_trade(self):
        if not require("ccxt", "pandas"):
            return
        symbol, timeframe = self.prompt_symbol_timeframe()
        iters = input("How many cycles? [5]: ").strip()
        iters = int(iters) if iters.isdigit() else 5
        engine = TradingEngine(self.data_engine, self.strategy, self.risk_cfg, self.env_cfg, self.ml)
        engine.paper_trade(symbol, timeframe, iterations=iters, poll_seconds=2)

    def action_live_trade(self):
        if not require("ccxt", "pandas"):
            return
        symbol, timeframe = self.prompt_symbol_timeframe()
        engine = TradingEngine(self.data_engine, self.strategy, self.risk_cfg, self.env_cfg, self.ml)
        engine.live_trade(symbol, timeframe)

    def action_report(self):
        path = os.path.join(DATA_DIR, "last_backtest_report.json")
        if os.path.exists(path):
            with open(path) as f:
                r = json.load(f)
            self._print_backtest_report(r)
        else:
            print("No backtest report found yet. Run a backtest first (option 2).")

        if os.path.exists(TRADE_LOG_PATH):
            with open(TRADE_LOG_PATH) as f:
                trades = json.load(f)
            print(f"\nLogged paper/live trades so far: {len(trades)}")
            for t in trades[-5:]:
                print(" ", t)

    def run(self):
        while True:
            self.menu()
            choice = input("Select an option: ").strip()
            try:
                if choice == "1":
                    self.action_download()
                elif choice == "2":
                    self.action_backtest()
                elif choice == "3":
                    self.action_train_ml()
                elif choice == "4":
                    self.action_paper_trade()
                elif choice == "5":
                    self.action_live_trade()
                elif choice == "6":
                    self.action_report()
                elif choice == "0":
                    print("Goodbye. Trade safely.")
                    break
                else:
                    print("Invalid option.")
            except KeyboardInterrupt:
                print("\nInterrupted. Returning to menu.")
            except Exception as e:
                log.error(f"Unhandled error in menu action: {e}")
            input("\nPress Enter to continue...")


# ==============================================================================
# ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    if pd is None or np is None:
        print("[FATAL] pandas and numpy are required for this script to run.")
        print("Install with: pip install pandas numpy")
        sys.exit(1)
    CLI().run()
