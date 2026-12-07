"""Página 3: Predicción de Riesgo de Fuga y Explicabilidad SHAP."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.components.charts import (
    plot_individual_shap_drivers,
    plot_shap_global_importance,
)
from app.components.data_loader import (
    load_employees_data,
    load_model_and_shap,
    load_predictions_data,
    render_sidebar_filters,
)

st.set_page_config(
    page_title="Riesgo de Fuga & SHAP | People Analytics",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Predicción de Riesgo de Fuga y Explicabilidad SHAP")
df = load_employees_data()
filtered_df = render_sidebar_filters(df)

artifacts, _, shap_df = load_model_and_shap()
preds_db = load_predictions_data()

if filtered_df.empty:
    st.warning("No hay colaboradores para la combinación de filtros seleccionada.")
    st.stop()

active_legajos = set(filtered_df[filtered_df["estado"] == "Activo"]["legajo"].tolist())
filtered_preds = preds_db[preds_db["legajo"].isin(active_legajos)].copy()

# Métricas del modelo predictivo
m = artifacts.metrics
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("ROC-AUC (Test)", f"{m.roc_auc:.3f}")
m2.metric("CV ROC-AUC (5-fold)", f"{m.cv_roc_auc_mean:.3f}")
m3.metric("PR-AUC", f"{m.pr_auc:.3f}")
m4.metric("F1-Score", f"{m.f1:.3f}")
m5.metric(
    "Activos en Riesgo Alto",
    f"{int((filtered_preds['risk_tier'] == 'Alto').sum())}",
    delta=f"de {len(filtered_preds)} activos filtrados",
    delta_color="off",
)

st.divider()

col_global, col_tiers = st.columns([1.3, 1])
with col_global:
    st.plotly_chart(
        plot_shap_global_importance(artifacts.global_importance, top_n=12),
        width="stretch",
    )

with col_tiers:
    st.subheader("🎯 Distribución de Riesgo en Activos")
    tier_counts = (
        filtered_preds["risk_tier"]
        .value_counts()
        .reindex(["Alto", "Medio", "Bajo"], fill_value=0)
        .reset_index()
    )
    tier_counts.columns = ["Nivel de Riesgo", "Colaboradores"]
    st.dataframe(tier_counts, width="stretch", hide_index=True)

    st.markdown("**Top Factores Accionables (Global):**")
    for _, row in artifacts.global_importance.head(5).iterrows():
        st.markdown(f"- **{row['feature']}** (`|SHAP| = {row['mean_abs_shap']:.4f}`)")

st.divider()
st.subheader("🔍 Diagnóstico Individual y Drivers SHAP")

if filtered_preds.empty:
    st.info("No hay colaboradores activos en el segmento filtrado.")
    st.stop()

filtered_preds["label"] = (
    filtered_preds["legajo"]
    + " — "
    + filtered_preds["nombre"]
    + " ("
    + filtered_preds["area"]
    + " | Riesgo "
    + (filtered_preds["churn_probability"] * 100).round(1).astype(str)
    + "%)"
)

selected_label = st.selectbox(
    "Seleccioná un colaborador activo (ordenado por mayor probabilidad de fuga):",
    options=filtered_preds["label"].tolist(),
)
selected_row = filtered_preds[filtered_preds["label"] == selected_label].iloc[0]
selected_legajo = str(selected_row["legajo"])

ind_left, ind_right = st.columns([1.4, 1])
with ind_left:
    shap_row = shap_df[shap_df["legajo"] == selected_legajo].iloc[0]
    st.plotly_chart(
        plot_individual_shap_drivers(
            shap_row,
            f"{selected_row['nombre']} ({selected_legajo})",
            top_n=10,
        ),
        width="stretch",
    )

with ind_right:
    st.markdown(f"### Ficha del Colaborador: {selected_row['nombre']}")
    st.write(f"- **Legajo:** `{selected_legajo}`")
    st.write(f"- **Área / Puesto:** {selected_row['area']} — {selected_row['puesto']} ({selected_row['seniority']})")
    st.write(f"- **Modalidad:** {selected_row['modalidad']}")
    st.write(f"- **Probabilidad estimada de fuga:** **{selected_row['churn_probability'] * 100:.1f}%** (`{selected_row['risk_tier']}`)")
    st.write(f"- **Compa-ratio:** `{selected_row['compa_ratio']:.2f}` | **Meses sin aumento:** `{int(selected_row['meses_desde_ultimo_aumento'])}` | **eNPS:** `{int(selected_row['satisfaccion_enps'])}/10`")
    st.markdown("**Principales drivers locales:**")
    st.write(f"1. {selected_row['top_driver_1']}")
    st.write(f"2. {selected_row['top_driver_2']}")
    st.write(f"3. {selected_row['top_driver_3']}")

st.divider()
st.subheader("📋 Lista de Acción Priorizada (desde SQLite)")
risk_filter = st.multiselect(
    "Filtrar niveles de riesgo en tabla:",
    options=["Alto", "Medio", "Bajo"],
    default=["Alto", "Medio"],
)
action_table = filtered_preds[filtered_preds["risk_tier"].isin(risk_filter)][
    [
        "legajo",
        "nombre",
        "area",
        "puesto",
        "seniority",
        "modalidad",
        "churn_probability",
        "risk_tier",
        "compa_ratio",
        "meses_desde_ultimo_aumento",
        "satisfaccion_enps",
        "top_driver_1",
        "top_driver_2",
    ]
]
st.dataframe(action_table, width="stretch", hide_index=True)

csv_bytes = action_table.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
st.download_button(
    label="⬇️ Descargar lista de retención (CSV)",
    data=csv_bytes,
    file_name="lista_retencion_riesgo_fuga.csv",
    mime="text/csv",
)

