from sqlalchemy import JSON, ForeignKey, Index, String, Text, text
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base, engine


def _scored_uniqueness() -> Index:
    """At most one scorable cell per origin and target date.

    MySQL 8 enforces it with a functional index; SQLite uses a partial index.
    """

    if engine.dialect.name == "sqlite":
        return Index(
            "uq_scored_origin_target", "origin_date", "target_date",
            unique=True, sqlite_where=text("score_status = 'scored'"),
        )
    return Index(
        "uq_scored_origin_target",
        text("(CASE WHEN score_status = 'scored' THEN origin_date END)"),
        text("(CASE WHEN score_status = 'scored' THEN target_date END)"),
        unique=True,
    )


class ForecastIssuance(Base):
    """One issued seven-day forecast cell and whether it is allowed to score.

    Only forecasts issued before the first actual reading of the target date are
    eligible.  Same-origin concurrent issuances keep only the first run; reruns
    of an already represented origin are recorded but never re-scored.
    """

    __tablename__ = "forecast_issuances"
    __table_args__ = (
        Index("ix_issuance_horizon_status", "step", "score_status"),
        Index("ix_issuance_origin", "origin_date"),
        _scored_uniqueness(),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("analysis_runs.id"), index=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"))
    origin_date: Mapped[str] = mapped_column(String(16))
    target_date: Mapped[str] = mapped_column(String(16), index=True)
    step: Mapped[int] = mapped_column()
    issued_at: Mapped[str] = mapped_column(String(32))
    hw_forecast: Mapped[float] = mapped_column()
    naive_forecast: Mapped[float] = mapped_column()
    actual_liters: Mapped[float | None] = mapped_column(nullable=True)
    # scored 表示可计分；excluded 保留留底但不参与 MAE。
    score_status: Mapped[str] = mapped_column(String(16))
    exclude_reason: Mapped[str | None] = mapped_column(Text)
    snapshots: Mapped[dict] = mapped_column(JSON, default=dict)
