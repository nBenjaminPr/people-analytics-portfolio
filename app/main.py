"""Entrypoint principal de la aplicación Streamlit de People Analytics & HR Tech."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.components.charts import (
    plot_headcount_by_area,
    plot_monthly_headcount_turnover,
)
from app.components.data_loader import load_employees_data, render_sidebar_filters
from app.components.kpis import render_executive_kpi_row
from src.analytics.kpis import (
    compute_executive_kpis,
    compute_monthly_headcount_and_attrition,
)
from src.analytics.survival import compute_retention_milestones

st.set_page_config(
    page_title="People Analytics & HR Tech | Portfolio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    """Renderiza la portada ejecutiva del tablero People Analytics."""
    st.title("📊 People Analytics & HR Tech — Tablero Ejecutivo")
    st.markdown(
        "Plataforma analítica **end-to-end** construida sobre datos **100% sintéticos** de una "
        "organización IT remota: pipeline ETL en Python + SQLAlchemy (SQLite migrable a PostgreSQL), "
        "análisis de supervivencia (`lifelines`) y predicción de fuga explicable (`scikit-learn` + `SHAP`)."
    )

    df = load_employees_data()
    filtered_df = render_sidebar_filters(df)

    with st.sidebar:
        st.divider()
        if st.button("🔄 Recalcular Pipeline Completo"):
            with st.spinner("Ejecutando ETL, Supervivencia y Scoring ML + SHAP..."):
                from src.pipeline import run_full_pipeline

                run_full_pipeline(regenerate_raw=False)
                st.cache_data.clear()
                st.cache_resource.clear()
            st.rerun()

    if filtered_df.empty:
        st.warning("No hay colaboradores para la combinación de filtros seleccionada.")
        return

    kpis = compute_executive_kpis(filtered_df)
    render_executive_kpi_row(kpis)

    st.divider()
    milestones = compute_retention_milestones(filtered_df, (6, 12, 24, 36))
    m_cols = st.columns(4)
    for col, (months, prob) in zip(m_cols, milestones.items()):
        col.info(f"**Retención Kaplan-Meier ({months}m):** {prob:.1f}%")

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(plot_headcount_by_area(filtered_df), width="stretch")
    with col_right:
        monthly_df = compute_monthly_headcount_and_attrition(filtered_df, months_back=24)
        st.plotly_chart(plot_monthly_headcount_turnover(monthly_df), width="stretch")

    st.subheader("🧭 Navegación del Portfolio")
    nav1, nav2, nav3 = st.columns(3)
    nav1.markdown(
        "**1. Overview de Dotación**\n\n"
        "Estructura de áreas, demografía (`Rango` etario, `Género`, `Nivel_educativo`), "
        "modalidad remota y bandas salariales."
    )
    nav2.markdown(
        "**2. Rotación & Supervivencia**\n\n"
        "Motivos de egreso, rotación segmentada, curvas **Kaplan-Meier** con test **Log-Rank** "
        "y Hazard Ratios de **Cox PH**."
    )
    nav3.markdown(
        "**3. Riesgo de Fuga & SHAP**\n\n"
        "Scoring predictivo individual desde SQLite, drivers globales y locales **SHAP** "
        "y exportación accionable para People Partners."
    )


if __name__ == "__main__":
    main()

