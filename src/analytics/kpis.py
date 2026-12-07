"""Cálculo de KPIs de People Analytics, rotación por segmento y series temporales."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date

import pandas as pd

from src.config import get_settings

COLUMN_NORMALIZATION: dict[str, str] = {
    "Legajo": "legajo",
    "Nombre": "nombre",
    "Área": "area",
    "Fecha_ingreso": "fecha_ingreso",
    "Puesto": "puesto",
    "Estado": "estado",
    "Fecha_nac": "fecha_nac",
    "Edad": "edad",
    "Rango": "rango",
    "Nivel_educativo": "nivel_educativo",
    "Fecha_baja": "fecha_baja",
    "Motivo": "motivo",
    "Género": "genero",
    "Seniority": "seniority",
    "Modalidad": "modalidad",
    "Pais": "pais",
    "Salario_mensual_USD": "salario_mensual_usd",
    "Meses_desde_ultimo_aumento": "meses_desde_ultimo_aumento",
    "Performance_score": "performance_score",
    "Satisfaccion_eNPS": "satisfaccion_enps",
    "Manager_id": "manager_id",
    "Antiguedad_dias": "antiguedad_dias",
    "Antiguedad_meses": "antiguedad_meses",
    "Rango_antiguedad": "rango_antiguedad",
    "Compa_ratio": "compa_ratio",
    "Es_baja": "es_baja",
    "Categoria_motivo": "categoria_motivo",
    "Cohorte_ingreso": "cohorte_ingreso",
}


@dataclass(frozen=True)
class ExecutiveKPIs:
    """Resumen ejecutivo de dotación, rotación, compensación y clima."""

    total_historico: int
    headcount_activo: int
    total_bajas: int
    bajas_voluntarias: int
    bajas_involuntarias: int
    tasa_rotacion_global_pct: float
    tasa_rotacion_voluntaria_pct: float
    tasa_retencion_pct: float
    antiguedad_media_activos_meses: float
    antiguedad_media_bajas_meses: float
    edad_media_activos: float
    salario_promedio_activos_usd: float
    enps_promedio_activos: float
    compa_ratio_promedio_activos: float

    def to_dict(self) -> dict[str, int | float]:
        """Devuelve el dataclass serializado como diccionario."""
        return asdict(self)


def normalize_analytics_df(df: pd.DataFrame) -> pd.DataFrame:
    """Uniformiza nombres de columnas (CSV TitleCase o SQL snake_case) y fechas."""
    normalized = df.copy()
    rename_map = {
        k: v for k, v in COLUMN_NORMALIZATION.items() if k in normalized.columns
    }
    if rename_map:
        normalized = normalized.rename(columns=rename_map)

    for date_col in ("fecha_ingreso", "fecha_nac", "fecha_baja"):
        if date_col in normalized.columns:
            normalized[date_col] = pd.to_datetime(normalized[date_col], errors="coerce")
    return normalized


def compute_executive_kpis(df: pd.DataFrame) -> ExecutiveKPIs:
    """Calcula los indicadores ejecutivos principales de People Analytics."""
    data = normalize_analytics_df(df)
    total = len(data)
    if total == 0:
        raise ValueError("El DataFrame está vacío; no es posible calcular KPIs.")

    activos = data[data["estado"] == "Activo"]
    bajas = data[data["es_baja"] == 1]

    bajas_vol = int((bajas["categoria_motivo"] == "Voluntaria").sum())
    bajas_inv = int((bajas["categoria_motivo"] == "Involuntaria").sum())
    total_bajas = len(bajas)
    headcount_activo = len(activos)

    tasa_global = round((total_bajas / total) * 100.0, 2)
    tasa_voluntaria = round((bajas_vol / total) * 100.0, 2)
    tasa_retencion = round(100.0 - tasa_global, 2)

    return ExecutiveKPIs(
        total_historico=total,
        headcount_activo=headcount_activo,
        total_bajas=total_bajas,
        bajas_voluntarias=bajas_vol,
        bajas_involuntarias=bajas_inv,
        tasa_rotacion_global_pct=tasa_global,
        tasa_rotacion_voluntaria_pct=tasa_voluntaria,
        tasa_retencion_pct=tasa_retencion,
        antiguedad_media_activos_meses=round(
            float(activos["antiguedad_meses"].mean()) if not activos.empty else 0.0, 2
        ),
        antiguedad_media_bajas_meses=round(
            float(bajas["antiguedad_meses"].mean()) if not bajas.empty else 0.0, 2
        ),
        edad_media_activos=round(
            float(activos["edad"].mean()) if not activos.empty else 0.0, 1
        ),
        salario_promedio_activos_usd=round(
            float(activos["salario_mensual_usd"].mean()) if not activos.empty else 0.0, 2
        ),
        enps_promedio_activos=round(
            float(activos["satisfaccion_enps"].mean()) if not activos.empty else 0.0, 2
        ),
        compa_ratio_promedio_activos=round(
            float(activos["compa_ratio"].mean()) if not activos.empty else 0.0, 3
        ),
    )


def compute_turnover_by_dimension(df: pd.DataFrame, dimension: str) -> pd.DataFrame:
    """Agrupa dotación, bajas, tasa de rotación y salario promedio por una dimensión."""
    data = normalize_analytics_df(df)
    dim_col = COLUMN_NORMALIZATION.get(dimension, dimension)
    if dim_col not in data.columns:
        raise ValueError(f"La dimensión '{dimension}' no existe en el dataset.")

    grouped = (
        data.groupby(dim_col, dropna=False)
        .agg(
            total_historico=("legajo", "count"),
            activos=("estado", lambda s: int((s == "Activo").sum())),
            bajas=("es_baja", "sum"),
            bajas_voluntarias=(
                "categoria_motivo",
                lambda s: int((s == "Voluntaria").sum()),
            ),
            salario_promedio_usd=("salario_mensual_usd", "mean"),
            enps_promedio=("satisfaccion_enps", "mean"),
            compa_ratio_medio=("compa_ratio", "mean"),
        )
        .reset_index()
        .rename(columns={dim_col: "segmento"})
    )
    grouped["tasa_rotacion_pct"] = (
        (grouped["bajas"] / grouped["total_historico"]) * 100.0
    ).round(2)
    grouped["tasa_voluntaria_pct"] = (
        (grouped["bajas_voluntarias"] / grouped["total_historico"]) * 100.0
    ).round(2)
    grouped["salario_promedio_usd"] = grouped["salario_promedio_usd"].round(2)
    grouped["enps_promedio"] = grouped["enps_promedio"].round(2)
    grouped["compa_ratio_medio"] = grouped["compa_ratio_medio"].round(3)

    return grouped.sort_values("tasa_rotacion_pct", ascending=False).reset_index(
        drop=True
    )


def compute_monthly_headcount_and_attrition(
    df: pd.DataFrame,
    months_back: int = 24,
    reference_date: date | None = None,
) -> pd.DataFrame:
    """Calcula dotación activa al cierre de cada mes, ingresos, bajas y tasa mensual."""
    data = normalize_analytics_df(df)
    ref_date = pd.Timestamp(reference_date or get_settings().reference_date)
    end_month = ref_date.to_period("M")
    start_month = end_month - (months_back - 1)
    periods = pd.period_range(start=start_month, end=end_month, freq="M")

    hire_periods = data["fecha_ingreso"].dt.to_period("M")
    exit_periods = data["fecha_baja"].dt.to_period("M")

    rows: list[dict[str, object]] = []
    for period in periods:
        month_end = period.to_timestamp(how="end")
        active_at_end = int(
            (
                (data["fecha_ingreso"] <= month_end)
                & (data["fecha_baja"].isna() | (data["fecha_baja"] > month_end))
            ).sum()
        )
        hires = int((hire_periods == period).sum())
        exits = int((exit_periods == period).sum())
        avg_hc = max(1.0, active_at_end + exits * 0.5)
        monthly_turnover_pct = round((exits / avg_hc) * 100.0, 2)
        rows.append(
            {
                "periodo": str(period),
                "fecha_corte_mes": month_end.date(),
                "headcount_cierre": active_at_end,
                "ingresos": hires,
                "bajas": exits,
                "tasa_rotacion_mensual_pct": monthly_turnover_pct,
            }
        )

    return pd.DataFrame(rows)

