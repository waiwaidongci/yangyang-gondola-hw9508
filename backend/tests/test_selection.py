"""Domain-level tests for per-horizon recent-pair model selection (stdlib only)."""

import unittest
from datetime import date, timedelta

from src.domain.project import analyze
from src.domain.selection import (
    FALLBACK_MODEL,
    HOLT_WINTERS,
    RECENT_PAIR_LIMIT,
    SEASONAL_NAIVE,
    ScoredPair,
    apply_choices,
    choose_for_horizon,
    choose_models,
)

START = date(2026, 1, 5)  # a Monday


def pair(index: int, step: int, hw_error: float, naive_error: float) -> ScoredPair:
    target = START + timedelta(days=index)
    return ScoredPair(
        origin=(target - timedelta(days=step)).isoformat(),
        target=target.isoformat(),
        step=step,
        actual=100.0,
        holt_winters=100.0 + hw_error,
        seasonal_naive=100.0 + naive_error,
    )


class SelectionRulesTest(unittest.TestCase):
    def test_fallback_when_fewer_than_four_pairs(self):
        for size in range(RECENT_PAIR_LIMIT):
            with self.subTest(size=size):
                choice = choose_for_horizon(3, [pair(i, 3, 0.0, 1.0) for i in range(size)])
                self.assertEqual(choice.model, FALLBACK_MODEL)
                self.assertEqual(choice.eligible_pairs, size)
                self.assertEqual(choice.used_pairs, size)
                self.assertIsNone(choice.hw_mae_liters)
                self.assertIn("不足", choice.basis)

    def test_exact_tie_keeps_seasonal_smoothing(self):
        pairs = [pair(i, 2, 5.0, 5.0) for i in range(4)]
        choice = choose_for_horizon(2, pairs)
        self.assertEqual(choice.model, HOLT_WINTERS)
        self.assertEqual(choice.hw_mae_liters, choice.naive_mae_liters)
        self.assertEqual(choice.mae_delta_liters, 0.0)
        self.assertIn("打平", choice.basis)

    def test_lower_mae_wins_for_each_model(self):
        hw_wins = choose_for_horizon(1, [pair(i, 1, 1.0, 4.0) for i in range(4)])
        self.assertEqual(hw_wins.model, HOLT_WINTERS)
        self.assertAlmostEqual(hw_wins.hw_mae_liters, 1.0)
        self.assertAlmostEqual(hw_wins.naive_mae_liters, 4.0)

        naive_wins = choose_for_horizon(1, [pair(i, 1, 6.0, 2.0) for i in range(4)])
        self.assertEqual(naive_wins.model, SEASONAL_NAIVE)
        self.assertAlmostEqual(naive_wins.mae_delta_liters, 4.0)

    def test_only_four_most_recent_pairs_count(self):
        # Five pairs: the oldest one (index 0) must be ignored. The recent four
        # favor the seasonal naive model; including the oldest would flip it.
        pairs = [pair(0, 4, 0.0, 50.0)] + [pair(i, 4, 10.0, 1.0) for i in range(1, 5)]
        choice = choose_for_horizon(4, pairs)
        self.assertEqual(choice.eligible_pairs, 5)
        self.assertEqual(choice.used_pairs, 4)
        self.assertEqual(choice.model, SEASONAL_NAIVE)
        self.assertEqual(choice.pair_targets, tuple(pair(i, 4, 0, 0).target for i in range(4, 0, -1)))

    def test_horizons_are_scored_independently(self):
        pairs = []
        for step in range(1, 8):
            # Odd horizons favor naive, even horizons favor smoothing.
            for i in range(4):
                if step % 2:
                    pairs.append(pair(step * 10 + i, step, 8.0, 1.0))
                else:
                    pairs.append(pair(step * 10 + i, step, 1.0, 8.0))
        choices = {choice.step: choice for choice in choose_models(pairs)}
        self.assertEqual(set(choices), set(range(1, 8)))
        for step, choice in choices.items():
            self.assertEqual(choice.model, SEASONAL_NAIVE if step % 2 else HOLT_WINTERS)

    def test_apply_choices_materializes_selected_forecasts(self):
        choices = choose_models([pair(i, step, 8.0, 1.0) for step in range(1, 8) for i in range(4)])
        hw = [10.0 + step for step in range(7)]
        naive = [20.0 + step for step in range(7)]
        selected = apply_choices(choices, hw, naive)
        self.assertEqual(selected, naive)

        choices = choose_models([pair(i, step, 1.0, 8.0) for step in range(1, 8) for i in range(4)])
        self.assertEqual(apply_choices(choices, hw, naive), hw)


class AnalyzeIntegrationTest(unittest.TestCase):
    def test_analyze_without_history_uses_fallback_and_keeps_both_forecasts(self):
        result = analyze(_demo_rows(), {})
        handover = next(table for table in result["tables"] if table["key"] == "staging_handover")
        self.assertEqual(len(handover["rows"]), 7)
        for row in handover["rows"]:
            self.assertEqual(row["selected_model"], HOLT_WINTERS)
            self.assertEqual(row["selected_liters"], row["hw_liters"])
            self.assertEqual(row["used_pairs"], 0)
            self.assertIn("不足", row["selection_basis"])
        keys = {table["key"] for table in result["tables"]}
        self.assertIn("model_selection", keys)
        self.assertIn("backtest_accuracy", keys)
        self.assertIn("rolling_backtest", keys)

    def test_analyze_switches_to_naive_when_recent_pairs_favor_it(self):
        scored = [pair(i, step, 9.0, 1.0) for step in range(1, 8) for i in range(4)]
        result = analyze(_demo_rows(), {}, scored_pairs=[vars(item) for item in scored])
        handover = next(table for table in result["tables"] if table["key"] == "staging_handover")
        for row in handover["rows"]:
            self.assertEqual(row["selected_model"], SEASONAL_NAIVE)
            self.assertEqual(row["selected_liters"], row["naive_liters"])
            self.assertEqual(row["used_pairs"], 4)

    def test_handover_selection_basis_is_frozen_inside_result(self):
        scored = [pair(i, 1, 1.0, 9.0) for i in range(4)]
        result = analyze(_demo_rows(), {}, scored_pairs=[vars(item) for item in scored])
        handover = next(table for table in result["tables"] if table["key"] == "staging_handover")
        first = handover["rows"][0]
        self.assertEqual(first["selected_model"], HOLT_WINTERS)
        self.assertIsNotNone(first["hw_recent_mae_liters"])
        # 两个模型的预测始终同时留底。
        self.assertIn("hw_liters", handover["columns"])
        self.assertIn("naive_liters", handover["columns"])


def _demo_rows():
    from src.domain.fixtures import demo_rows

    return demo_rows()


if __name__ == "__main__":
    unittest.main(verbosity=2)
