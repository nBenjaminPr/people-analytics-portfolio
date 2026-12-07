"""Tarjetas de KPIs ejecutivos para el tablero Streamlit."""

from __future__ import annotations

import streamlit as st

from src.analytics.kpis import ExecutiveKPIs


def render_executive_kpi_row(kpis: ExecutiveKPIs) -> None:
    """Renderiza una fila de tarjetas métricas clave de People Analytics."""
    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        label="Headcount Activo",
        value=f"{kpis.headcount_activo:,}",
        delta=f"{kpis.total_historico:,} histórico",
        delta_color="off",
    )
    col2.metric(
        label="Rotación Global",
        value=f"{kpis.tasa_rotacion_global_pct:.1f}%",
        delta=f"{kpis.total_bajas} bajas ({kpis.bajas_voluntarias} vol.)",
        delta_color="inverse",
    )
    col3.metric(
        label="Retención Global",
        value=f"{kpis.tasa_retencion_pct:.1f}%",
        delta=f"Antig. media {kpis.antiguedad_media_activos_meses:.1f} m",
        delta_color="normal",
    )
    col4.metric(
        label="Salario Promedio (Activos)",
        value=f"USD {kpis.salario_promedio_activos_usd:,.0f}",
        delta=f"Compa-ratio {kpis.compa_ratio_promedio_activos:.2f}",
        delta_color="off",
    )
    col5.metric(
        label="eNPS Promedio",
        value=f"{kpis.enps_promedio_activos:.1f} / 10",
        delta=f"Edad media {kpis.edad_media_activos:.1f} años",
        delta_color="off",
    )

