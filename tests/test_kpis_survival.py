"""Pruebas unitarias para KPIs de People Analytics y análisis de supervivencia."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.analytics.kpis import (
    compute_executive_kpis,
    compute_monthly_headcount_and_attrition,
    compute_turnover_by_dimension,
)
from src.analytics.survival import (
    compute_retention_milestones,
    fit_cox_proportional_hazards,
    fit_kaplan_meier,
    run_logrank_test,
)
from src.etl.cleaning import clean_employees_df
from src.etl.features import build_features


@pytest.fixture(scope="module")
def sample_processed_df(sample_raw_df: pd.DataFrame) -> pd.DataFrame:
    cleaned = clean_employees_df(sample_raw_df, reference_date=date(2026, 12, 1))
    return build_features(cleaned, reference_date=date(2026, 12, 1))


def test_executive_kpis_consistency(sample_processed_df: pd.DataFrame) -> None:
    """Verifica coherencia aritmética de KPIs ejecutivos."""
    kpis = compute_executive_kpis(sample_processed_df)
    assert kpis.total_historico == len(sample_processed_df)
    assert kpis.headcount_activo + kpis.total_bajas == kpis.total_historico
    assert kpis.bajas_voluntarias + kpis.bajas_involuntarias == kpis.total_bajas
    assert round(kpis.tasa_rotacion_global_pct + kpis.tasa_retencion_pct, 2) == 100.0
    assert kpis.salario_promedio_activos_usd > 0
    assert 1.0 <= kpis.enps_promedio_activos <= 10.0


def test_turnover_by_dimension_and_monthly_series(
    sample_processed_df: pd.DataFrame,
) -> None:
    """Verifica segmentación por área y serie temporal mensual."""
    by_area = compute_turnover_by_dimension(sample_processed_df, "area")
    assert not by_area.empty
    assert int(by_area["total_historico"].sum()) == len(sample_processed_df)
    assert int(by_area["bajas"].sum()) == int(sample_processed_df["Es_baja"].sum())

    monthly = compute_monthly_headcount_and_attrition(
        sample_processed_df, months_back=12, reference_date=date(2026, 12, 1)
    )
    assert len(monthly) == 12
    assert (monthly["headcount_cierre"] >= 0).all()
    assert (monthly["tasa_rotacion_mensual_pct"] >= 0).all()


def test_kaplan_meier_and_logrank(sample_processed_df: pd.DataFrame) -> None:
    """Verifica curvas Kaplan-Meier (monotonía) y test Log-Rank."""
    km_global = fit_kaplan_meier(sample_processed_df)
    assert not km_global.empty
    assert (km_global["survival_prob"] <= 100.0).all()
    assert (km_global["survival_prob"] >= 0.0).all()
    assert km_global["survival_prob"].is_monotonic_decreasing

    km_mod = fit_kaplan_meier(sample_processed_df, group_col="modalidad")
    assert set(km_mod["grupo"].unique()).issubset({"Remoto", "Híbrido", "Presencial"})

    milestones = compute_retention_milestones(sample_processed_df, (6, 12, 24))
    assert set(milestones.keys()) == {6, 12, 24}
    assert milestones[6] >= milestones[12] >= milestones[24]

    lr = run_logrank_test(sample_processed_df, group_col="modalidad")
    assert 0.0 <= lr.p_value <= 1.0


def test_cox_proportional_hazards(sample_processed_df: pd.DataFrame) -> None:
    """Verifica ajuste de Cox PH, C-index y tabla de Hazard Ratios."""
    cox = fit_cox_proportional_hazards(sample_processed_df, penalizer=0.2)
    assert 0.5 <= cox.concordance_index <= 1.0
    assert not cox.hazard_ratios.empty
    assert (cox.hazard_ratios["hazard_ratio"] > 0).all()

