"""Análisis de supervivencia (Kaplan-Meier, Log-Rank y regresión de Cox PH)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

from src.analytics.kpis import COLUMN_NORMALIZATION, normalize_analytics_df
from src.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class LogRankResult:
    """Resultado de contraste estadístico Log-Rank entre grupos."""

    group_col: str
    test_statistic: float
    p_value: float
    significant_at_05: bool


@dataclass(frozen=True)
class CoxModelResult:
    """Resumen del modelo semiparamétrico de riesgos proporcionales de Cox."""

    concordance_index: float
    hazard_ratios: pd.DataFrame


def fit_kaplan_meier(
    df: pd.DataFrame, group_col: str | None = None
) -> pd.DataFrame:
    """Estima curvas de retención Kaplan-Meier global o segmentadas por grupo.

    Args:
        df: Dataset de empleados con ``antiguedad_meses`` y ``es_baja``.
        group_col: Columna opcional para comparar curvas por segmento.

    Returns:
        DataFrame ordenado con timeline, probabilidad de supervivencia e IC 95%.
    """
    data = normalize_analytics_df(df)
    if data.empty:
        raise ValueError("El DataFrame está vacío para ajustar Kaplan-Meier.")

    frames: list[pd.DataFrame] = []
    if group_col is None:
        groups = [("Global", data)]
    else:
        col = COLUMN_NORMALIZATION.get(group_col, group_col)
        if col not in data.columns:
            raise ValueError(f"La columna '{group_col}' no existe en el dataset.")
        groups = [(str(name), sub) for name, sub in data.groupby(col, dropna=False)]

    for label, sub_df in groups:
        kmf = KaplanMeierFitter()
        kmf.fit(
            durations=sub_df["antiguedad_meses"],
            event_observed=sub_df["es_baja"],
            label=label,
        )
        ci = kmf.confidence_interval_survival_function_
        curve = pd.DataFrame(
            {
                "timeline_meses": kmf.survival_function_.index.astype(float),
                "survival_prob": (kmf.survival_function_[label].values * 100.0).round(2),
                "ci_lower": (ci.iloc[:, 0].values * 100.0).round(2),
                "ci_upper": (ci.iloc[:, 1].values * 100.0).round(2),
                "grupo": label,
                "n_sujetos": len(sub_df),
                "n_eventos": int(sub_df["es_baja"].sum()),
            }
        )
        frames.append(curve)

    return pd.concat(frames, ignore_index=True)


def run_logrank_test(df: pd.DataFrame, group_col: str) -> LogRankResult:
    """Evalúa si existen diferencias significativas de supervivencia entre grupos."""
    data = normalize_analytics_df(df)
    col = COLUMN_NORMALIZATION.get(group_col, group_col)
    if col not in data.columns:
        raise ValueError(f"La columna '{group_col}' no existe en el dataset.")

    if data[col].nunique(dropna=False) < 2:
        raise ValueError(
            f"Se requieren al menos 2 grupos en '{group_col}' para el test Log-Rank."
        )

    res = multivariate_logrank_test(
        event_durations=data["antiguedad_meses"],
        groups=data[col],
        event_observed=data["es_baja"],
    )
    return LogRankResult(
        group_col=col,
        test_statistic=round(float(res.test_statistic), 4),
        p_value=round(float(res.p_value), 6),
        significant_at_05=bool(res.p_value < 0.05),
    )


def compute_retention_milestones(
    df: pd.DataFrame,
    milestones_months: tuple[int, ...] = (6, 12, 24, 36),
) -> dict[int, float]:
    """Calcula la probabilidad estimada de retención (%) a horizontes clave en meses."""
    data = normalize_analytics_df(df)
    kmf = KaplanMeierFitter()
    kmf.fit(
        durations=data["antiguedad_meses"],
        event_observed=data["es_baja"],
        label="Global",
    )
    return {
        m: round(float(kmf.predict(m)) * 100.0, 2) for m in milestones_months
    }


def fit_cox_proportional_hazards(
    df: pd.DataFrame, penalizer: float = 0.1
) -> CoxModelResult:
    """Ajusta un modelo de riesgos proporcionales de Cox para cuantificar Hazard Ratios.

    Args:
        df: Dataset de empleados con variables de compensación, clima y modalidad.
        penalizer: Regularización L2 para estabilidad numérica.

    Returns:
        ``CoxModelResult`` con índice de concordancia (C-index) y tabla de Hazard Ratios.
    """
    data = normalize_analytics_df(df)
    feature_cols = [
        "antiguedad_meses",
        "es_baja",
        "compa_ratio",
        "satisfaccion_enps",
        "meses_desde_ultimo_aumento",
        "performance_score",
        "edad",
    ]
    model_df = data[feature_cols].copy()

    # Dummies con categoría base clara ('Remoto' para modalidad)
    model_df["modalidad_hibrido"] = (data["modalidad"] == "Híbrido").astype(int)
    model_df["modalidad_presencial"] = (data["modalidad"] == "Presencial").astype(int)
    model_df["es_area_tech_core"] = (
        data["area"].isin(["Ingeniería de Software", "Data & Analytics"])
    ).astype(int)

    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(
        model_df,
        duration_col="antiguedad_meses",
        event_col="es_baja",
    )

    summary = cph.summary.reset_index().rename(columns={"covariate": "variable"})
    hr_df = pd.DataFrame(
        {
            "variable": summary["variable"],
            "coef": summary["coef"].round(4),
            "hazard_ratio": summary["exp(coef)"].round(4),
            "ci_lower": summary["exp(coef) lower 95%"].round(4),
            "ci_upper": summary["exp(coef) upper 95%"].round(4),
            "p_value": summary["p"].round(5),
        }
    )
    hr_df["abs_coef"] = hr_df["coef"].abs()
    hr_df = (
        hr_df.sort_values("abs_coef", ascending=False)
        .drop(columns=["abs_coef"])
        .reset_index(drop=True)
    )

    c_index = round(float(cph.concordance_index_), 4)
    logger.info("Modelo Cox PH ajustado exitosamente (C-index=%.4f).", c_index)
    return CoxModelResult(concordance_index=c_index, hazard_ratios=hr_df)

