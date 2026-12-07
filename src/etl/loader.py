"""Carga transaccional en SQLite/PostgreSQL y orquestación del pipeline ETL."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, delete

from src.config import get_settings
from src.database.models import (
    AttritionEvent,
    ChurnPrediction,
    Employee,
    create_db_engine,
    get_session_factory,
    init_db,
)
from src.etl.cleaning import clean_employees_df, extract_raw_csv
from src.etl.features import build_features
from src.logger import get_logger

logger = get_logger(__name__)


def _to_employee_model(row: pd.Series) -> Employee:
    manager_val = row.get("Manager_id")
    manager_id = None if pd.isna(manager_val) else str(manager_val)
    motivo_val = row.get("Motivo")
    motivo = None if pd.isna(motivo_val) else str(motivo_val)
    cat_val = row.get("Categoria_motivo")
    categoria_motivo = None if pd.isna(cat_val) else str(cat_val)
    fecha_baja = None if pd.isna(row["Fecha_baja"]) else row["Fecha_baja"]

    return Employee(
        legajo=str(row["Legajo"]),
        nombre=str(row["Nombre"]),
        area=str(row["Área"]),
        fecha_ingreso=row["Fecha_ingreso"],
        puesto=str(row["Puesto"]),
        estado=str(row["Estado"]),
        fecha_nac=row["Fecha_nac"],
        edad=int(row["Edad"]),
        rango=str(row["Rango"]),
        nivel_educativo=str(row["Nivel_educativo"]),
        fecha_baja=fecha_baja,
        motivo=motivo,
        genero=str(row["Género"]),
        seniority=str(row["Seniority"]),
        modalidad=str(row["Modalidad"]),
        pais=str(row["Pais"]),
        salario_mensual_usd=int(row["Salario_mensual_USD"]),
        meses_desde_ultimo_aumento=int(row["Meses_desde_ultimo_aumento"]),
        performance_score=float(row["Performance_score"]),
        satisfaccion_enps=int(row["Satisfaccion_eNPS"]),
        manager_id=manager_id,
        antiguedad_dias=int(row["Antiguedad_dias"]),
        antiguedad_meses=float(row["Antiguedad_meses"]),
        rango_antiguedad=str(row["Rango_antiguedad"]),
        compa_ratio=float(row["Compa_ratio"]),
        es_baja=int(row["Es_baja"]),
        categoria_motivo=categoria_motivo,
        cohorte_ingreso=str(row["Cohorte_ingreso"]),
    )


def _to_attrition_event(row: pd.Series) -> AttritionEvent:
    exit_date = row["Fecha_baja"]
    return AttritionEvent(
        legajo=str(row["Legajo"]),
        fecha_baja=exit_date,
        anio_baja=int(exit_date.year),
        mes_baja=int(exit_date.month),
        motivo=str(row["Motivo"]),
        categoria_motivo=str(row["Categoria_motivo"]),
        antiguedad_meses_al_egreso=float(row["Antiguedad_meses"]),
        area=str(row["Área"]),
        seniority=str(row["Seniority"]),
    )


def load_to_database(
    processed_df: pd.DataFrame,
    engine: Engine | None = None,
    replace_existing: bool = True,
) -> tuple[int, int]:
    """Persiste empleados y eventos de baja de forma transaccional e idempotente.

    Returns:
        Tupla ``(total_employees_loaded, total_attrition_events_loaded)``.
    """
    db_engine = engine or create_db_engine()
    init_db(db_engine)
    session_factory = get_session_factory(db_engine)

    employees = [_to_employee_model(row) for _, row in processed_df.iterrows()]
    exits = [
        _to_attrition_event(row)
        for _, row in processed_df[processed_df["Es_baja"] == 1].iterrows()
    ]

    with session_factory() as session:
        with session.begin():
            if replace_existing:
                session.execute(delete(ChurnPrediction))
                session.execute(delete(AttritionEvent))
                session.execute(delete(Employee))
            session.add_all(employees)
            session.add_all(exits)

    logger.info(
        "Carga en base de datos exitosa: %d empleados y %d eventos de baja.",
        len(employees),
        len(exits),
    )
    return len(employees), len(exits)


def save_processed_csv(
    processed_df: pd.DataFrame, output_path: Path | None = None
) -> Path:
    """Guarda el dataset procesado en CSV UTF-8."""
    target = output_path or get_settings().processed_data_path
    target.parent.mkdir(parents=True, exist_ok=True)
    processed_df.to_csv(target, index=False, encoding="utf-8-sig")
    logger.info("Dataset procesado exportado en: %s", target)
    return target


def run_etl_pipeline(
    raw_path: Path | None = None,
    processed_path: Path | None = None,
    database_url: str | None = None,
) -> pd.DataFrame:
    """Ejecuta el pipeline ETL completo: Extract -> Clean -> Features -> Load."""
    settings = get_settings()
    raw_df = extract_raw_csv(raw_path or settings.raw_data_path)
    clean_df = clean_employees_df(raw_df, reference_date=settings.reference_date)
    processed_df = build_features(clean_df, reference_date=settings.reference_date)

    save_processed_csv(processed_df, processed_path or settings.processed_data_path)
    engine = create_db_engine(database_url or settings.database_url)
    load_to_database(processed_df, engine=engine, replace_existing=True)
    return processed_df


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ejecuta el pipeline ETL de People Analytics hacia SQLite/PostgreSQL."
    )
    parser.add_argument("--raw-path", type=Path, default=None)
    parser.add_argument("--processed-path", type=Path, default=None)
    parser.add_argument("--database-url", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_etl_pipeline(
        raw_path=args.raw_path,
        processed_path=args.processed_path,
        database_url=args.database_url,
    )

