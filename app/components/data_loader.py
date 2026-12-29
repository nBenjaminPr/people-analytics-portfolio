"""Capa de carga cacheada desde SQLite/PostgreSQL y filtros globales para Streamlit."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import streamlit as st

from src.analytics.kpis import normalize_analytics_df
from src.config import get_settings
from src.database.models import create_db_engine
from src.database.queries import fetch_employees_df, fetch_latest_predictions_df

if TYPE_CHECKING:
    from src.analytics.churn_model import ChurnModelArtifacts


@st.cache_data(show_spinner="Cargando nómina desde base de datos...")
def load_employees_data() -> pd.DataFrame:
    """Carga empleados desde la base SQL; ejecuta el pipeline si aún no existe."""
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    try:
        df = fetch_employees_df(engine=engine)
    except Exception:
        df = pd.DataFrame()

    if df.empty:
        from src.pipeline import run_full_pipeline

        run_full_pipeline(regenerate_raw=not settings.raw_data_path.exists())
        df = fetch_employees_df(engine=engine)

    return normalize_analytics_df(df)


@st.cache_data(show_spinner="Cargando predicciones de riesgo desde SQL...")
def load_predictions_data() -> pd.DataFrame:
    """Recupera el scoring de riesgo y drivers SHAP persistidos en SQLite."""
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    try:
        df = fetch_latest_predictions_df(engine=engine)
    except Exception:
        df = pd.DataFrame()

    if df.empty:
        from src.pipeline import run_full_pipeline

        run_full_pipeline(regenerate_raw=not settings.raw_data_path.exists())
        df = fetch_latest_predictions_df(engine=engine)

    return df


@st.cache_resource(show_spinner="Calculando explicabilidad SHAP del modelo...")
def load_model_and_shap() -> tuple[ChurnModelArtifacts, pd.DataFrame, pd.DataFrame]:
    """Entrena el modelo reproducible y retorna artefactos + matriz SHAP completa."""
    from src.analytics.churn_model import score_active_employees, train_churn_model

    df = load_employees_data()
    settings = get_settings()
    artifacts = train_churn_model(df, seed=settings.random_seed)
    scored_df, shap_df = score_active_employees(artifacts, df)
    return artifacts, scored_df, shap_df


def render_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Renderiza filtros globales en la barra lateral y devuelve el DataFrame filtrado."""
    st.sidebar.header("Filtros de Segmentación")

    areas = sorted(df["area"].dropna().unique().tolist())
    selected_areas = st.sidebar.multiselect(
        "Área", options=areas, default=areas
    )

    modalities = sorted(df["modalidad"].dropna().unique().tolist())
    selected_modalities = st.sidebar.multiselect(
        "Modalidad", options=modalities, default=modalities
    )

    seniorities = sorted(df["seniority"].dropna().unique().tolist())
    selected_seniorities = st.sidebar.multiselect(
        "Seniority", options=seniorities, default=seniorities
    )

    countries = sorted(df["pais"].dropna().unique().tolist())
    selected_countries = st.sidebar.multiselect(
        "País", options=countries, default=countries
    )

    mask = (
        df["area"].isin(selected_areas)
        & df["modalidad"].isin(selected_modalities)
        & df["seniority"].isin(selected_seniorities)
        & df["pais"].isin(selected_countries)
    )
    filtered = df[mask].copy()

    st.sidebar.divider()
    st.sidebar.caption(
        f"Registros filtrados: **{len(filtered)}** / {len(df)} "
        f"(Activos: **{int((filtered['estado'] == 'Activo').sum())}**)"
    )
    return filtered

