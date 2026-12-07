"""Pruebas para gráficos Plotly, notebooks y smoke-tests de la app Streamlit."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from app.components.charts import (
    plot_attrition_reasons,
    plot_cox_forest,
    plot_demographics_distribution,
    plot_headcount_by_area,
    plot_individual_shap_drivers,
    plot_kaplan_meier,
    plot_monthly_headcount_turnover,
    plot_salary_by_seniority,
    plot_shap_global_importance,
    plot_turnover_by_dimension,
)
from src.analytics.churn_model import score_active_employees, train_churn_model
from src.analytics.kpis import (
    compute_monthly_headcount_and_attrition,
    compute_turnover_by_dimension,
    normalize_analytics_df,
)
from src.analytics.survival import fit_cox_proportional_hazards, fit_kaplan_meier
from src.etl.cleaning import clean_employees_df
from src.etl.features import build_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def normalized_df(sample_raw_df: pd.DataFrame) -> pd.DataFrame:
    cleaned = clean_employees_df(sample_raw_df, reference_date=date(2026, 12, 1))
    featured = build_features(cleaned, reference_date=date(2026, 12, 1))
    return normalize_analytics_df(featured)


def test_all_plotly_chart_builders_return_figures(normalized_df: pd.DataFrame) -> None:
    """Valida que todos los constructores Plotly generen objetos Figure válidos."""
    monthly = compute_monthly_headcount_and_attrition(
        normalized_df, months_back=12, reference_date=date(2026, 12, 1)
    )
    turnover = compute_turnover_by_dimension(normalized_df, "area")
    km = fit_kaplan_meier(normalized_df, group_col="modalidad")
    cox = fit_cox_proportional_hazards(normalized_df, penalizer=0.2)
    artifacts = train_churn_model(normalized_df, seed=42)
    _, shap_df = score_active_employees(artifacts, normalized_df)

    figures = [
        plot_headcount_by_area(normalized_df),
        plot_demographics_distribution(normalized_df, "rango", "Rango Etario"),
        plot_salary_by_seniority(normalized_df),
        plot_monthly_headcount_turnover(monthly),
        plot_turnover_by_dimension(turnover, "Área"),
        plot_attrition_reasons(normalized_df),
        plot_kaplan_meier(km, "KM Modalidad"),
        plot_cox_forest(cox.hazard_ratios),
        plot_shap_global_importance(artifacts.global_importance),
        plot_individual_shap_drivers(shap_df.iloc[0], "LEG-TEST"),
    ]
    for fig in figures:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1


def test_notebooks_are_valid_json_nbformat() -> None:
    """Verifica que los notebooks tengan estructura nbformat v4 válida."""
    for nb_name in (
        "01_eda_dotacion_rotacion.ipynb",
        "02_survival_y_churn_modeling.ipynb",
    ):
        nb_path = PROJECT_ROOT / "notebooks" / nb_name
        assert nb_path.exists()
        content = json.loads(nb_path.read_text(encoding="utf-8"))
        assert content["nbformat"] == 4
        assert len(content["cells"]) >= 3


@pytest.mark.parametrize(
    "script_rel",
    [
        "app/main.py",
        "app/pages/01_overview_dotacion.py",
        "app/pages/02_rotacion_supervivencia.py",
        "app/pages/03_riesgo_fuga_shap.py",
    ],
)
def test_streamlit_pages_render_without_exceptions(script_rel: str) -> None:
    """Ejecuta un smoke test de cada página Streamlit usando AppTest."""
    at = AppTest.from_file(str(PROJECT_ROOT / script_rel), default_timeout=30)
    at.run()
    assert not at.exception, f"Excepción en {script_rel}: {at.exception}"

