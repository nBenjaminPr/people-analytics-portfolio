"""Ingeniería de atributos para People Analytics, Supervivencia y ML."""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.config import get_settings
from src.logger import get_logger

logger = get_logger(__name__)

INVOLUNTARY_REASONS: frozenset[str] = frozenset(
    {"Desvinculación por desempeño", "Reestructuración"}
)


def classify_tenure_band(months: float) -> str:
    """Clasifica la antigüedad en meses dentro de bandas estándar de RRHH."""
    if months < 6:
        return "< 6m"
    if months < 12:
        return "6-12m"
    if months < 24:
        return "1-2 años"
    if months < 48:
        return "2-4 años"
    return "4+ años"


def classify_attrition_category(estado: str, motivo: str | None) -> str | None:
    """Distingue bajas voluntarias de involuntarias para análisis de retención."""
    if estado != "Baja":
        return None
    if motivo in INVOLUNTARY_REASONS:
        return "Involuntaria"
    return "Voluntaria"


def build_features(
    clean_df: pd.DataFrame,
    reference_date: date | None = None,
) -> pd.DataFrame:
    """Agrega métricas derivadas de antigüedad, compensación y cohortes.

    Args:
        clean_df: DataFrame validado por ``clean_employees_df``.
        reference_date: Fecha de corte para calcular antigüedad de activos.

    Returns:
        DataFrame enriquecido con columnas derivadas listas para persistencia y ML.
    """
    ref_date = reference_date or get_settings().reference_date
    df = clean_df.copy()

    def _tenure_days(row: pd.Series) -> int:
        end_date = row["Fecha_baja"] if row["Estado"] == "Baja" else ref_date
        return max(1, (end_date - row["Fecha_ingreso"]).days)

    df["Antiguedad_dias"] = df.apply(_tenure_days, axis=1).astype(int)
    df["Antiguedad_meses"] = (df["Antiguedad_dias"] / 30.4375).round(2)
    df["Rango_antiguedad"] = df["Antiguedad_meses"].apply(classify_tenure_band)

    # Compa-ratio relativo a la mediana del par (Área, Seniority)
    group_medians = df.groupby(["Área", "Seniority"])["Salario_mensual_USD"].transform(
        "median"
    )
    df["Compa_ratio"] = (df["Salario_mensual_USD"] / group_medians).round(3)

    df["Es_baja"] = (df["Estado"] == "Baja").astype(int)
    df["Categoria_motivo"] = df.apply(
        lambda r: classify_attrition_category(r["Estado"], r["Motivo"]),
        axis=1,
    )
    df["Cohorte_ingreso"] = df["Fecha_ingreso"].apply(
        lambda d: f"{d.year}-Q{(d.month - 1) // 3 + 1}"
    )

    logger.info(
        "Feature engineering completado: Antigüedad media=%.1f meses | Compa-ratio medio=%.3f.",
        float(df["Antiguedad_meses"].mean()),
        float(df["Compa_ratio"].mean()),
    )
    return df

