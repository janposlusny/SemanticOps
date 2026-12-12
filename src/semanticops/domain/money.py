"""Fixed-point micro-USD monetary helpers (1 USD = 1,000,000 micro-USD)."""

from __future__ import annotations

from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

MICRO_USD = 1_000_000
_SCALE = Decimal(MICRO_USD)


def usd_to_micros_ceil(amount: float | int | Decimal) -> int:
    """Convert non-negative USD amount to integer micro-USD, rounding UP conservatively."""
    dec = amount if isinstance(amount, Decimal) else Decimal(str(amount))
    if dec < 0:
        raise ValueError(f"Negative USD amount not permitted: {amount}")
    return int((dec * _SCALE).to_integral_value(rounding=ROUND_CEILING))


def usd_to_micros_floor(amount: float | int | Decimal) -> int:
    """Convert non-negative USD cap/budget to integer micro-USD, rounding DOWN conservatively."""
    dec = amount if isinstance(amount, Decimal) else Decimal(str(amount))
    if dec < 0:
        raise ValueError(f"Negative USD amount not permitted: {amount}")
    return int((dec * _SCALE).to_integral_value(rounding=ROUND_FLOOR))


def micros_to_usd(micros: int) -> float:
    """Convert integer micro-USD back to a float USD value."""
    return float(Decimal(micros) / _SCALE)
