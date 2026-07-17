"""OneOPES paper cadence mapping (PACE, exchange, multithermal)."""

from __future__ import annotations

__all__ = [
    "expected_exchange_interval",
    "expected_multithermal_pace",
    "validate_oneopes_cadence",
]


def expected_exchange_interval(leading_pace: int) -> int:
    """Exchange every ~10th deposition (paper: exchange 10× faster than leading PACE)."""
    return max(1, int(leading_pace) // 10)


def expected_multithermal_pace(leading_pace: int) -> int:
    """MultiThermal PACE = leading PACE / 100 (paper)."""
    return max(1, int(leading_pace) // 100)


def validate_oneopes_cadence(
    *,
    leading_pace: int,
    exchange_interval: int,
    multithermal_pace: int | None = None,
) -> None:
    """Raise if cadence ordering violates the paper's relative frequencies."""
    pace = max(1, int(leading_pace))
    if int(exchange_interval) <= 0:
        return
    ex = max(1, int(exchange_interval))
    expected_ex = expected_exchange_interval(pace)
    if ex != expected_ex:
        raise ValueError(
            f"exchange_interval={ex} but paper OneOPES expects leading_pace//10={expected_ex} "
            f"(leading_pace={pace})",
        )
    if multithermal_pace is not None:
        expected_mt = expected_multithermal_pace(pace)
        if int(multithermal_pace) != expected_mt:
            raise ValueError(
                f"multithermal_pace={multithermal_pace} but paper expects "
                f"leading_pace//100={expected_mt}",
            )
