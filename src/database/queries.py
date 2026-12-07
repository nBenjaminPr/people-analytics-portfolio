"""Consultas SQL analíticas reutilizables sobre la base SQLAlchemy."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import Engine, case, func, select

from src.database.models import (
    AttritionEvent,
    ChurnPrediction,
    Employee,
    create_db_engine,
)


def fetch_employees_df(engine: Engine | None = None) -> pd.DataFrame:
    """Recupera la tabla completa de empleados desde SQL hacia un DataFrame."""
    db_engine = engine or create_db_engine()
    stmt = select(Employee).order_by(Employee.legajo)
    with db_engine.connect() as conn:
        df = pd.read_sql(stmt, conn)
    return df


def get_area_summary_sql(engine: Engine | None = None) -> pd.DataFrame:
    """Calcula dotación activa, bajas, tasa de rotación y salario promedio por área en SQL."""
    db_engine = engine or create_db_engine()
    activos_expr = func.sum(case((Employee.estado == "Activo", 1), else_=0))
    bajas_expr = func.sum(Employee.es_baja)
    total_expr = func.count(Employee.legajo)

    stmt = (
        select(
            Employee.area.label("area"),
            total_expr.label("total_historico"),
            activos_expr.label("activos"),
            bajas_expr.label("bajas"),
            func.round(
                (bajas_expr * 100.0) / func.nullif(total_expr, 0), 2
            ).label("tasa_rotacion_pct"),
            func.round(func.avg(Employee.salario_mensual_usd), 2).label(
                "salario_promedio_usd"
            ),
            func.round(func.avg(Employee.satisfaccion_enps), 2).label("enps_promedio"),
        )
        .group_by(Employee.area)
        .order_by(activos_expr.desc())
    )
    with db_engine.connect() as conn:
        return pd.read_sql(stmt, conn)


def get_attrition_by_reason_sql(engine: Engine | None = None) -> pd.DataFrame:
    """Agrupa eventos de baja por motivo y categoría (Voluntaria / Involuntaria)."""
    db_engine = engine or create_db_engine()
    stmt = (
        select(
            AttritionEvent.motivo.label("motivo"),
            AttritionEvent.categoria_motivo.label("categoria_motivo"),
            func.count(AttritionEvent.id).label("cantidad"),
            func.round(
                func.avg(AttritionEvent.antiguedad_meses_al_egreso), 1
            ).label("antiguedad_media_meses"),
        )
        .group_by(AttritionEvent.motivo, AttritionEvent.categoria_motivo)
        .order_by(func.count(AttritionEvent.id).desc())
    )
    with db_engine.connect() as conn:
        return pd.read_sql(stmt, conn)


def get_attrition_timeline_sql(engine: Engine | None = None) -> pd.DataFrame:
    """Devuelve la serie temporal mensual de bajas desde la tabla attrition_events."""
    db_engine = engine or create_db_engine()
    stmt = (
        select(
            AttritionEvent.anio_baja.label("anio"),
            AttritionEvent.mes_baja.label("mes"),
            func.count(AttritionEvent.id).label("bajas"),
        )
        .group_by(AttritionEvent.anio_baja, AttritionEvent.mes_baja)
        .order_by(AttritionEvent.anio_baja, AttritionEvent.mes_baja)
    )
    with db_engine.connect() as conn:
        return pd.read_sql(stmt, conn)


def fetch_latest_predictions_df(engine: Engine | None = None) -> pd.DataFrame:
    """Recupera las predicciones de riesgo de fuga junto con datos básicos del colaborador."""
    db_engine = engine or create_db_engine()
    stmt = (
        select(
            ChurnPrediction.legajo,
            Employee.nombre,
            Employee.area,
            Employee.puesto,
            Employee.seniority,
            Employee.modalidad,
            Employee.compa_ratio,
            Employee.satisfaccion_enps,
            Employee.meses_desde_ultimo_aumento,
            ChurnPrediction.churn_probability,
            ChurnPrediction.risk_tier,
            ChurnPrediction.top_driver_1,
            ChurnPrediction.top_driver_2,
            ChurnPrediction.top_driver_3,
            ChurnPrediction.model_version,
            ChurnPrediction.scored_at,
        )
        .join(Employee, ChurnPrediction.legajo == Employee.legajo)
        .order_by(ChurnPrediction.churn_probability.desc())
    )
    with db_engine.connect() as conn:
        return pd.read_sql(stmt, conn)

