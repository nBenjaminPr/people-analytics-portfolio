"""Pruebas unitarias e integración para el modelo predictivo y explicabilidad SHAP."""

from __future__ import annotations

from datetime import date
import sys

import pandas as pd
import pytest

from src.analytics.churn_model import (
    _get_shap_module,
    save_predictions_to_db,
    score_active_employees,
    train_churn_model,
)
from src.database.models import create_db_engine
from src.database.queries import fetch_latest_predictions_df
from src.etl.cleaning import clean_employees_df
from src.etl.features import build_features
from src.etl.loader import load_to_database
from src.pipeline import run_full_pipeline


def test_train_score_shap_and_persist(
    sample_raw_df: pd.DataFrame, tmp_path
) -> None:
    """Entrena Random Forest, calcula SHAP individual y guarda en SQLite."""
    cleaned = clean_employees_df(sample_raw_df, reference_date=date(2026, 12, 1))
    featured = build_features(cleaned, reference_date=date(2026, 12, 1))

    db_file = tmp_path / "ml_test.db"
    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    load_to_database(featured, engine=engine)

    artifacts = train_churn_model(featured, seed=42)
    assert 0.50 <= artifacts.metrics.roc_auc <= 1.0
    assert not artifacts.global_importance.empty
    assert (artifacts.global_importance["mean_abs_shap"] >= 0).all()

    scored_df, shap_df = score_active_employees(artifacts, featured)
    activos_count = int((featured["Estado"] == "Activo").sum())
    assert len(scored_df) == activos_count
    assert len(shap_df) == activos_count
    assert scored_df["churn_probability"].between(0.0, 1.0).all()
    assert set(scored_df["risk_tier"].unique()).issubset({"Alto", "Medio", "Bajo"})
    assert scored_df["top_driver_1"].str.len().gt(0).all()

    saved_count = save_predictions_to_db(scored_df, engine=engine)
    assert saved_count == activos_count

    persisted = fetch_latest_predictions_df(engine=engine)
    assert len(persisted) == activos_count
    assert persisted["churn_probability"].is_monotonic_decreasing


def test_full_pipeline_orchestrator(tmp_path) -> None:
    """Verifica ejecución end-to-end desde generación hasta predicciones en DB."""
    raw_csv = tmp_path / "raw.csv"
    proc_csv = tmp_path / "processed.csv"
    db_file = tmp_path / "full.db"

    summary = run_full_pipeline(
        regenerate_raw=True,
        n_employees=150,
        seed=77,
        raw_path=raw_csv,
        processed_path=proc_csv,
        database_url=f"sqlite:///{db_file.as_posix()}",
    )

    assert raw_csv.exists()
    assert proc_csv.exists()
    assert db_file.exists()
    assert summary.kpis.total_historico == 150
    assert summary.predictions_saved == summary.kpis.headcount_activo
    assert summary.model_artifacts.metrics.roc_auc > 0.55


def test_missing_shap_raises_actionable_error(monkeypatch) -> None:
    """Verifica que la ausencia de shap produzca un error claro apuntando a .venv."""
    monkeypatch.setitem(sys.modules, "shap", None)
    with pytest.raises(ModuleNotFoundError, match=r"\.venv"):
        _get_shap_module()

