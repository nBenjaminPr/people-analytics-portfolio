"""Gráficos interactivos Plotly con estética ejecutiva para People Analytics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE_PRIMARY = "#2563EB"
PALETTE_ACCENT = "#0EA5E9"
PALETTE_DANGER = "#EF4444"
PALETTE_WARN = "#F59E0B"
PALETTE_SUCCESS = "#10B981"
TEMPLATE = "plotly_white"


def plot_headcount_by_area(df: pd.DataFrame) -> go.Figure:
    """Gráfico de barras horizontales con dotación activa vs bajas por área."""
    summary = (
        df.groupby("area", as_index=False)
        .agg(
            Activos=("estado", lambda s: int((s == "Activo").sum())),
            Bajas=("es_baja", "sum"),
        )
        .sort_values("Activos", ascending=True)
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=summary["area"],
            x=summary["Activos"],
            name="Activos",
            orientation="h",
            marker_color=PALETTE_PRIMARY,
        )
    )
    fig.add_trace(
        go.Bar(
            y=summary["area"],
            x=summary["Bajas"],
            name="Bajas históricas",
            orientation="h",
            marker_color=PALETTE_DANGER,
        )
    )
    fig.update_layout(
        title="Dotación Activa y Bajas Históricas por Área",
        barmode="stack",
        template=TEMPLATE,
        xaxis_title="Cantidad de colaboradores",
        yaxis_title="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=20, t=55, b=20),
    )
    return fig


def plot_demographics_distribution(df: pd.DataFrame, column: str, title: str) -> go.Figure:
    """Distribución de activos por una dimensión demográfica o de modalidad."""
    activos = df[df["estado"] == "Activo"]
    counts = (
        activos[column]
        .value_counts()
        .reset_index()
        .rename(columns={column: "categoria", "count": "cantidad"})
    )
    fig = px.bar(
        counts,
        x="categoria",
        y="cantidad",
        text="cantidad",
        color="categoria",
        template=TEMPLATE,
        title=title,
    )
    fig.update_traces(textposition="outside", showlegend=False)
    fig.update_layout(
        xaxis_title="",
        yaxis_title="Colaboradores activos",
        margin=dict(l=10, r=20, t=55, b=20),
    )
    return fig


def plot_salary_by_seniority(df: pd.DataFrame) -> go.Figure:
    """Boxplot de compensación mensual USD por Seniority y Modalidad (activos)."""
    activos = df[df["estado"] == "Activo"]
    order = ["Trainee/Junior", "Semi-Senior", "Senior", "Lead/Staff"]
    fig = px.box(
        activos,
        x="seniority",
        y="salario_mensual_usd",
        color="modalidad",
        category_orders={"seniority": order},
        template=TEMPLATE,
        title="Bandas Salariales Mensuales (USD) por Seniority y Modalidad",
        labels={
            "seniority": "Seniority",
            "salario_mensual_usd": "Salario mensual (USD)",
            "modalidad": "Modalidad",
        },
    )
    fig.update_layout(margin=dict(l=10, r=20, t=55, b=20))
    return fig


def plot_monthly_headcount_turnover(monthly_df: pd.DataFrame) -> go.Figure:
    """Gráfico combinado de headcount mensual al cierre y tasa de rotación mensual (%)."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=monthly_df["periodo"],
            y=monthly_df["headcount_cierre"],
            name="Headcount activo",
            marker_color=PALETTE_ACCENT,
            opacity=0.75,
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=monthly_df["periodo"],
            y=monthly_df["tasa_rotacion_mensual_pct"],
            name="Rotación mensual (%)",
            mode="lines+markers",
            line=dict(color=PALETTE_DANGER, width=2.5),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title="Evolución Mensual de Dotación y Tasa de Rotación",
        template=TEMPLATE,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=20, t=55, b=20),
    )
    fig.update_yaxes(title_text="Headcount activo", secondary_y=False)
    fig.update_yaxes(title_text="Rotación mensual (%)", secondary_y=True)
    return fig


def plot_turnover_by_dimension(turnover_df: pd.DataFrame, label: str) -> go.Figure:
    """Barras horizontales ordenadas con tasa de rotación (%) por segmento."""
    ordered = turnover_df.sort_values("tasa_rotacion_pct", ascending=True)
    fig = px.bar(
        ordered,
        x="tasa_rotacion_pct",
        y="segmento",
        orientation="h",
        text=ordered["tasa_rotacion_pct"].map(lambda v: f"{v:.1f}%"),
        color="tasa_rotacion_pct",
        color_continuous_scale="Reds",
        template=TEMPLATE,
        title=f"Tasa de Rotación (%) por {label}",
        hover_data=["activos", "bajas", "salario_promedio_usd", "enps_promedio"],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        coloraxis_showscale=False,
        xaxis_title="Tasa de rotación (%)",
        yaxis_title="",
        margin=dict(l=10, r=40, t=55, b=20),
    )
    return fig


def plot_attrition_reasons(df: pd.DataFrame) -> go.Figure:
    """Desglose de motivos de baja diferenciando rotación voluntaria e involuntaria."""
    bajas = df[df["es_baja"] == 1]
    grouped = (
        bajas.groupby(["motivo", "categoria_motivo"], as_index=False)
        .agg(cantidad=("legajo", "count"))
        .sort_values("cantidad", ascending=True)
    )
    fig = px.bar(
        grouped,
        x="cantidad",
        y="motivo",
        color="categoria_motivo",
        orientation="h",
        text="cantidad",
        color_discrete_map={
            "Voluntaria": PALETTE_DANGER,
            "Involuntaria": PALETTE_WARN,
        },
        template=TEMPLATE,
        title="Motivos de Egreso (Voluntaria vs. Involuntaria)",
        labels={"categoria_motivo": "Categoría", "cantidad": "Bajas", "motivo": ""},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(margin=dict(l=10, r=30, t=55, b=20))
    return fig


def plot_kaplan_meier(km_df: pd.DataFrame, title: str) -> go.Figure:
    """Curvas de supervivencia Kaplan-Meier (%) con bandas de confianza del 95%."""
    fig = go.Figure()
    palette = px.colors.qualitative.Set2
    for idx, (group_name, sub) in enumerate(km_df.groupby("grupo")):
        color = palette[idx % len(palette)]
        fig.add_trace(
            go.Scatter(
                x=sub["timeline_meses"],
                y=sub["survival_prob"],
                mode="lines",
                name=f"{group_name} (n={int(sub['n_sujetos'].iloc[0])})",
                line=dict(color=color, width=2.5, shape="hv"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=pd.concat([sub["timeline_meses"], sub["timeline_meses"][::-1]]),
                y=pd.concat([sub["ci_upper"], sub["ci_lower"][::-1]]),
                fill="toself",
                fillcolor=color,
                opacity=0.12,
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    fig.update_layout(
        title=title,
        template=TEMPLATE,
        xaxis_title="Antigüedad (meses)",
        yaxis_title="Probabilidad de retención (%)",
        yaxis=dict(range=[0, 103]),
        margin=dict(l=10, r=20, t=55, b=20),
    )
    return fig


def plot_cox_forest(hazard_df: pd.DataFrame) -> go.Figure:
    """Forest plot de Hazard Ratios (IC 95%) del modelo de riesgos proporcionales de Cox."""
    ordered = hazard_df.iloc[::-1].copy()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ordered["hazard_ratio"],
            y=ordered["variable"],
            mode="markers",
            marker=dict(
                size=10,
                color=[
                    PALETTE_DANGER if hr > 1.0 else PALETTE_SUCCESS
                    for hr in ordered["hazard_ratio"]
                ],
            ),
            error_x=dict(
                type="data",
                symmetric=False,
                array=ordered["ci_upper"] - ordered["hazard_ratio"],
                arrayminus=ordered["hazard_ratio"] - ordered["ci_lower"],
                thickness=1.6,
            ),
            hovertemplate=(
                "<b>%{y}</b><br>Hazard Ratio: %{x:.3f}<br>"
                "IC 95%: [%{customdata[0]:.3f}, %{customdata[1]:.3f}]<br>"
                "p-value: %{customdata[2]:.4f}<extra></extra>"
            ),
            customdata=ordered[["ci_lower", "ci_upper", "p_value"]].values,
            showlegend=False,
        )
    )
    fig.add_vline(x=1.0, line_dash="dash", line_color="gray")
    fig.update_layout(
        title="Hazard Ratios (Cox PH) — Factores de Riesgo (>1 aumenta fuga)",
        template=TEMPLATE,
        xaxis_title="Hazard Ratio (escala lineal)",
        yaxis_title="",
        margin=dict(l=10, r=20, t=55, b=20),
    )
    return fig


def plot_shap_global_importance(global_imp_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Importancia global de variables medida como media de |SHAP|."""
    top = global_imp_df.head(top_n).iloc[::-1]
    fig = px.bar(
        top,
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        template=TEMPLATE,
        title=f"Top {min(top_n, len(top))} Variables que Explican el Riesgo de Fuga (SHAP Global)",
        color="mean_abs_shap",
        color_continuous_scale="Blues",
    )
    fig.update_layout(
        coloraxis_showscale=False,
        xaxis_title="Impacto promedio absoluto sobre probabilidad de baja (|SHAP|)",
        yaxis_title="",
        margin=dict(l=10, r=20, t=55, b=20),
    )
    return fig


def plot_individual_shap_drivers(
    shap_row: pd.Series, employee_label: str, top_n: int = 10
) -> go.Figure:
    """Explicación local SHAP para un colaborador específico (+riesgo vs -riesgo)."""
    values = shap_row.drop(labels=["legajo"], errors="ignore").astype(float)
    top_idx = values.abs().sort_values(ascending=False).head(top_n).index
    top_vals = values.loc[top_idx].sort_values()

    colors = [PALETTE_DANGER if v > 0 else PALETTE_SUCCESS for v in top_vals.values]
    fig = go.Figure(
        go.Bar(
            x=top_vals.values,
            y=top_vals.index,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in top_vals.values],
            textposition="outside",
        )
    )
    fig.add_vline(x=0.0, line_color="gray", line_width=1)
    fig.update_layout(
        title=f"Explicabilidad SHAP Individual — {employee_label}",
        template=TEMPLATE,
        xaxis_title="Contribución SHAP (rojo = aumenta riesgo, verde = retiene)",
        yaxis_title="",
        margin=dict(l=10, r=40, t=55, b=20),
    )
    return fig

