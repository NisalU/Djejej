"""
position_sizing.py
Dynamic Position Sizing based on account risk percentage and stop distance.
"""


def dynamic_position_size(account_balance: float, risk_pct: float,
                           entry_price: float, stop_price: float,
                           max_leverage: float = 1.0) -> dict:
    """
    Calculates position size so that a stop-out risks exactly `risk_pct`
    of account_balance.

    risk_pct: e.g. 0.01 for 1% risk per trade
    Returns dict with quantity (in base asset units), notional value, and
    the leverage that would be required to hold that notional.
    """
    if entry_price <= 0 or stop_price <= 0:
        raise ValueError("Prices must be positive")

    risk_amount = account_balance * risk_pct
    stop_distance = abs(entry_price - stop_price)
    if stop_distance == 0:
        raise ValueError("Stop distance cannot be zero")

    quantity = risk_amount / stop_distance
    notional = quantity * entry_price
    required_leverage = notional / account_balance if account_balance > 0 else 0

    if required_leverage > max_leverage:
        # scale down to respect max leverage constraint
        scale = max_leverage / required_leverage
        quantity *= scale
        notional *= scale
        required_leverage = max_leverage

    return {
        "quantity": round(quantity, 6),
        "notional": round(notional, 2),
        "risk_amount": round(risk_amount, 2),
        "stop_distance": stop_distance,
        "required_leverage": round(required_leverage, 2),
    }
