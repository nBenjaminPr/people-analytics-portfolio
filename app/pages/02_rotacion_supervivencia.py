"""Página 2: Rotación, Motivos de Baja y Análisis de Supervivencia (lifelines)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.components.charts import (
    plot_attrition_reasons,
    plot_cox_forest,
    plot_kaplan_meier,
    plot_monthly_headcount_turnover,
    plot_turnover_by_dimension,
)
from app.components.data_loader import load_employees_data, render_sidebar_filters
from src.analytics.kpis import (
    compute_monthly_headcount_and_attrition,
    compute_turnover_by_dimension,
)
from src.analytics.survival import (
    fit_cox_proportional_hazards,
    fit_kaplan_meier,
    run_logrank_test,
)

st.set_page_config(
    page_title="Rotación & Supervivencia | People Analytics",
    page_icon="📉",
    layout="wide",
)

st.title("📉 Rotación, Motivos de Baja y Supervivencia (Kaplan-Meier & Cox PH)")
df = load_employees_data()
filtered_df = render_sidebar_filters(df)

if filtered_df.empty:
    st.warning("No hay colaboradores para la combinación de filtros seleccionada.")
    st.stop()

dim_options = {
    "Área": "area",
    "Modalidad": "modalidad",
    "Seniority": "seniority",
    "Rango Etario": "rango",
    "País": "pais",
    "Género": "genero",
}
selected_label = st.selectbox(
    "Dimensión para analizar rotación y curvas de supervivencia:",
    options=list(dim_options.keys()),
    index=1,
)
selected_dim = dim_options[selected_label]

col1, col2 = st.columns(2)
with col1:
    turnover_df = compute_turnover_by_dimension(filtered_df, selected_dim)
    st.plotly_chart(
        plot_turnover_by_dimension(turnover_df, selected_label), width="stretch"
    )
with col2:
    if int(filtered_df["es_baja"].sum()) > 0:
        st.plotly_chart(plot_attrition_reasons(filtered_df), width="stretch")
    else:
        st.info("No se registran bajas en el segmento seleccionado.")

monthly_df = compute_monthly_headcount_and_attrition(filtered_df, months_back=24)
st.plotly_chart(plot_monthly_headcount_turnover(monthly_df), width="stretch")

st.divider()
st.subheader("⏳ Análisis de Supervivencia y Retención por Antigüedad")

surv_left, surv_right = st.columns([1.2, 1])
with surv_left:
    km_df = fit_kaplan_meier(filtered_df, group_col=selected_dim)
    st.plotly_chart(
        plot_kaplan_meier(km_df, f"Curva de Retención Kaplan-Meier por {selected_label}"),
        width="stretch",
    )
    if filtered_df[selected_dim].nunique() >= 2 and int(filtered_df["es_baja"].sum()) > 0:
        lr = run_logrank_test(filtered_df, selected_dim)
        badge = "Estadísticamente significativa (p < 0.05)" if lr.significant_at_05 else "No significativa (p >= 0.05)"
        st.caption(
            f"**Test Log-Rank ({selected_label}):** estadístico = `{lr.test_statistic:.3f}`, "
            f"`p-value = {lr.p_value:.5f}` → **{badge}**."
        )

with surv_right:
    if int(filtered_df["es_baja"].sum()) >= 10:
        try:
            cox_res = fit_cox_proportional_hazards(filtered_df, penalizer=0.1)
            st.plotly_chart(plot_cox_forest(cox_res.hazard_ratios), width="stretch")
            st.caption(
                f"**Índice de Concordancia (C-index Cox PH):** `{cox_res.concordance_index:.4f}`"
            )
        except Exception as exc:
            st.info(f"No fue posible ajustar Cox PH para el subconjunto filtrado: {exc}")
    else:
        st.info("Se requieren al menos 10 eventos de baja en el filtro actual para ajustar Cox PH.")

