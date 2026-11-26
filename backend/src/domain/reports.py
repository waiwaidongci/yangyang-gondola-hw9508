"""Prepare flat, export-ready worksheet rows with an explicit column order."""

from datetime import date
from math import ceil

from .backtest import ForecastCheck
from .smoothing import HoltWinters

MODEL_LABELS = {"holt_winters": "季节平滑", "seasonal_naive": "季节朴素"}
WEEKDAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def table(key: str, title: str, labels: dict[str, str], rows: list[dict]) -> dict:
    return {
        "key": key, "title": title, "columns": list(labels), "labels": labels,
        "rows": [{column: round(row[column], 6) if isinstance(row[column], float) else row[column]
                  for column in labels} for row in rows],
    }


def handover(dates: list[str], hw: list[float], naive: list[float], limit: int,
             choices: list[dict], selected: list[float]) -> dict:
    rows = []
    choice_by_step = {choice["step"]: choice for choice in choices}
    for step, (day, forecast, reference, staging_forecast) in enumerate(
            zip(dates, hw, naive, selected), start=1):
        choice = choice_by_step[step]
        staging = ceil(round(staging_forecast, 6))
        shortfall = max(0, staging - limit)
        rows.append({
            "date": day, "weekday": WEEKDAYS[date.fromisoformat(day).weekday()], "step": step,
            "hw_liters": forecast, "naive_liters": reference,
            "selected_model": choice["selected_model"],
            "selected_model_label": MODEL_LABELS[choice["selected_model"]],
            "selected_liters": staging_forecast,
            "eligible_pairs": choice["eligible_pairs"], "used_pairs": choice["used_pairs"],
            "hw_recent_mae_liters": choice["hw_mae_liters"],
            "naive_recent_mae_liters": choice["naive_mae_liters"],
            "mae_delta_liters": choice["mae_delta_liters"], "selection_basis": choice["selection_basis"],
            "staging_liters": staging,
            "limit_liters": limit, "shortfall_liters": shortfall,
            "action": "需协调" if shortfall else "常规备水",
        })
    return table("staging_handover", "七日备水交班单", {
        "date": "值班日期", "weekday": "星期", "step": "预测提前天数", "hw_liters": "季节平滑预测（升）",
        "naive_liters": "上周同日实测（升）", "selected_model": "选用模型键",
        "selected_model_label": "选用模型", "selected_liters": "选用点预测（升）",
        "eligible_pairs": "可计分预测对数", "used_pairs": "近四对取用对数",
        "hw_recent_mae_liters": "季节平滑近四对 MAE（升）",
        "naive_recent_mae_liters": "季节朴素近四对 MAE（升）",
        "mae_delta_liters": "近四对 MAE 差值（升）", "selection_basis": "选模型依据",
        "staging_liters": "备水需求（整升）", "limit_liters": "早班上限（升）",
        "shortfall_liters": "待协调差额（升）", "action": "交班安排",
    }, rows)


def model_choices(choices: list[dict]) -> dict:
    return table("model_selection", "各提前天数模型选择依据", {
        "step": "预测提前天数", "selected_model": "选用模型键", "selected_model_label": "选用模型",
        "eligible_pairs": "可计分预测对数", "used_pairs": "近四对取用对数",
        "hw_mae_liters": "季节平滑近四对 MAE（升）", "naive_mae_liters": "季节朴素近四对 MAE（升）",
        "mae_delta_liters": "近四对 MAE 差值（升）", "selection_basis": "选模型依据",
        "pair_target_dates": "取用预测的目标日期",
    }, [
        {**choice, "selected_model_label": MODEL_LABELS[choice["selected_model"]]} for choice in choices
    ])


def forecast_ledger(rows: list[dict]) -> dict:
    return table("forecast_ledger", "签发预测计分台账", {
        "origin_date": "签发起点（最后一条可见日期）", "target_date": "目标日期", "step": "预测提前天数",
        "run_id": "签发行 ID", "issued_at": "签发时间", "score_status": "计分状态",
        "exclude_reason": "不计分原因", "actual_liters": "首条实测（升）",
        "hw_liters": "季节平滑预测（升）", "naive_liters": "季节朴素预测（升）",
        "hw_error_liters": "季节平滑有符号误差（升）", "naive_error_liters": "季节朴素有符号误差（升）",
    }, rows)


def trace(checks: list[ForecastCheck]) -> dict:
    return table("rolling_backtest", "滚动起点逐日回测", {
        "origin_date": "起点（最后一条可见日期）", "target_date": "目标日期", "step": "预测提前天数",
        "actual_liters": "实测（升）", "hw_liters": "季节平滑预测（升）", "naive_liters": "季节朴素预测（升）",
        "hw_error_liters": "季节平滑有符号误差（升）", "naive_error_liters": "季节朴素有符号误差（升）",
    }, [
        {"origin_date": row.origin, "target_date": row.target, "step": row.step, "actual_liters": row.actual,
         "hw_liters": row.holt_winters, "naive_liters": row.seasonal_naive,
         "hw_error_liters": row.holt_winters - row.actual, "naive_error_liters": row.seasonal_naive - row.actual}
        for row in checks
    ])


def accuracy(rows: list[dict]) -> dict:
    return table("backtest_accuracy", "总体与提前天数误差对照", {
        "scope": "比较范围", "samples": "起点与目标配对数", "hw_mae_liters": "季节平滑 MAE（升）",
        "naive_mae_liters": "季节朴素 MAE（升）", "mae_delta_liters": "季节平滑减季节朴素 MAE（升）",
        "hw_rmse_liters": "季节平滑 RMSE（升）", "naive_rmse_liters": "季节朴素 RMSE（升）",
        "hw_bias_liters": "季节平滑平均有符号误差（升）", "naive_bias_liters": "季节朴素平均有符号误差（升）",
    }, rows)


def final_state(model: HoltWinters, first_date: str, last_date: str) -> dict:
    start_phase = date.fromisoformat(first_date).weekday()
    return table("fit_state", "终测截点与周季节分量", {
        "weekday": "星期", "from_date": "首条观测日期", "through_date": "拟合截至日期", "observations": "观测天数",
        "alpha": "水平系数", "beta": "趋势系数", "gamma": "季节系数", "level_liters": "末日水平（升）",
        "trend_liters_per_day": "末日趋势（升/天）", "seasonal_liters": "星期分量（升）",
    }, [
        {"weekday": weekday, "from_date": first_date, "through_date": last_date, "observations": model.observed,
         "alpha": model.alpha, "beta": model.beta, "gamma": model.gamma, "level_liters": model.level,
         "trend_liters_per_day": model.trend, "seasonal_liters": model.seasonal[(phase - start_phase) % len(WEEKDAYS)]}
        for phase, weekday in enumerate(WEEKDAYS)
    ])
