"""Página 1: Overview de Dotación, Demografía y Compensación."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.components.charts import (
    plot_demographics_distribution,
    plot_headcount_by_area,
    plot_salary_by_seniority,
)
from app.components.data_loader import load_employees_data, render_sidebar_filters
from app.components.kpis import render_executive_kpi_row
from src.analytics.kpis import compute_executive_kpis

st.set_page_config(
    page_title="Overview Dotación | People Analytics",
    page_icon="👥",
    layout="wide",
)

st.title("👥 Overview de Dotación, Demografía y Compensación")
df = load_employees_data()
filtered_df = render_sidebar_filters(df)

if filtered_df.empty:
    st.warning("No hay colaboradores para la combinación de filtros seleccionada.")
    st.stop()

render_executive_kpi_row(compute_executive_kpis(filtered_df))
st.divider()

c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(plot_headcount_by_area(filtered_df), width="stretch")
with c2:
    st.plotly_chart(plot_salary_by_seniority(filtered_df), width="stretch")

c3, c4, c5 = st.columns(3)
with c3:
    st.plotly_chart(
        plot_demographics_distribution(filtered_df, "rango", "Distribución por Rango Etario (Activos)"),
        width="stretch",
    )
with c4:
    st.plotly_chart(
        plot_demographics_distribution(filtered_df, "genero", "Distribución por Género (Activos)"),
        width="stretch",
    )
with c5:
    st.plotly_chart(
        plot_demographics_distribution(
            filtered_df, "modalidad", "Distribución por Modalidad (Activos)"
        ),
        width="stretch",
    )

c6, c7 = st.columns(2)
with c6:
    st.plotly_chart(
        plot_demographics_distribution(
            filtered_df, "nivel_educativo", "Nivel Educativo (Activos)"
        ),
        width="stretch",
    )
with c7:
    st.plotly_chart(
        plot_demographics_distribution(filtered_df, "pais", "Distribución Geográfica (Activos)"),
        width="stretch",
    )

with st.expander("📋 Explorar nómina filtrada"):
    display_cols = [
        "legajo",
        "nombre",
        "area",
        "puesto",
        "seniority",
        "estado",
        "modalidad",
        "pais",
        "edad",
        "rango",
        "antiguedad_meses",
        "salario_mensual_usd",
        "compa_ratio",
        "satisfaccion_enps",
    ]
    st.dataframe(filtered_df[display_cols], width="stretch", hide_index=True)

