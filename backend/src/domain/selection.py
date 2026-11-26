"""Per-horizon model choice based on the most recent scored forecast pairs.

Two models compete for each lead time (1..7 days): additive Holt–Winters
(``holt_winters``) and the seasonal naïve method (``seasonal_naive``).  For a
given horizon the choice uses the four most recent pairs whose forecasts were
issued before the first actual reading and whose target has since been matched
to a real reading.  The model with the lower mean absolute error wins; an exact
tie keeps the Holt–Winters / seasonal-smoothing choice.  With fewer than four
eligible pairs the seasonal-smoothing model is retained as the fallback.
"""

from dataclasses import dataclass

from .settings import DAYS_PER_WEEK

HOLT_WINTERS = "holt_winters"
SEASONAL_NAIVE = "seasonal_naive"
RECENT_PAIR_LIMIT = 4
# 打平或不足四对时沿用季节平滑（加性 Holt–Winters）。
FALLBACK_MODEL = HOLT_WINTERS


@dataclass(frozen=True)
class ScoredPair:
    """One forecast-vs-actual pair that is allowed to count for scoring."""

    origin: str
    target: str
    step: int
    actual: float
    holt_winters: float
    seasonal_naive: float


@dataclass(frozen=True)
class HorizonChoice:
    step: int
    model: str
    eligible_pairs: int
    used_pairs: int
    hw_mae_liters: float | None
    naive_mae_liters: float | None
    mae_delta_liters: float | None
    basis: str
    pair_targets: tuple[str, ...]

    def as_row(self) -> dict:
        return {
            "step": self.step,
            "selected_model": self.model,
            "eligible_pairs": self.eligible_pairs,
            "used_pairs": self.used_pairs,
            "hw_mae_liters": self.hw_mae_liters,
            "naive_mae_liters": self.naive_mae_liters,
            "mae_delta_liters": self.mae_delta_liters,
            "selection_basis": self.basis,
            "pair_target_dates": ",".join(self.pair_targets),
        }


def _mae(pairs: tuple[ScoredPair, ...], attr: str) -> float:
    return sum(abs(getattr(pair, attr) - pair.actual) for pair in pairs) / len(pairs)


def choose_for_horizon(step: int, pairs: list[ScoredPair]) -> HorizonChoice:
    """Pick a model for one lead time using only eligible scored pairs."""

    horizon = sorted(
        (pair for pair in pairs if pair.step == step),
        key=lambda pair: (pair.target, pair.origin),
        reverse=True,
    )
    eligible = len(horizon)
    recent = tuple(horizon[:RECENT_PAIR_LIMIT])
    if eligible < RECENT_PAIR_LIMIT:
        return HorizonChoice(
            step, FALLBACK_MODEL, eligible, len(recent), None, None, None,
            f"可计分预测仅 {eligible} 对，不足 {RECENT_PAIR_LIMIT} 对，沿用季节平滑。",
            tuple(pair.target for pair in recent),
        )
    hw_mae = _mae(recent, HOLT_WINTERS)
    naive_mae = _mae(recent, SEASONAL_NAIVE)
    delta = hw_mae - naive_mae
    if delta < 0:
        model, reason = HOLT_WINTERS, "近四对预测季节平滑 MAE 更小，选用季节平滑。"
    elif delta > 0:
        model, reason = SEASONAL_NAIVE, "近四对预测季节朴素 MAE 更小，选用季节朴素。"
    else:
        model, reason = FALLBACK_MODEL, "近四对预测双方 MAE 打平，沿用季节平滑。"
    return HorizonChoice(
        step, model, eligible, len(recent), hw_mae, naive_mae, delta, reason,
        tuple(pair.target for pair in recent),
    )


def choose_models(pairs: list[ScoredPair]) -> list[HorizonChoice]:
    """Return one frozen choice per lead time, horizons 1 through 7."""

    return [choose_for_horizon(step, pairs) for step in range(1, DAYS_PER_WEEK + 1)]


def apply_choices(choices: list[HorizonChoice], hw: list[float], naive: list[float]) -> list[float]:
    """Materialize the seven selected point forecasts in horizon order."""

    by_step = {choice.step: choice for choice in choices}
    selected = []
    for index, step in enumerate(range(1, DAYS_PER_WEEK + 1)):
        choice = by_step[step]
        selected.append(naive[index] if choice.model == SEASONAL_NAIVE else hw[index])
    return selected
