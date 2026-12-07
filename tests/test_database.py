"""Pruebas de integración para modelos SQLAlchemy, carga idempotente y consultas SQL."""

from __future__ import annotations

from datetime import date

import pandas as pd
from sqlalchemy import func, select

from src.database.models import AttritionEvent, Employee, create_db_engine, get_session_factory
from src.database.queries import (
    fetch_employees_df,
    get_area_summary_sql,
    get_attrition_by_reason_sql,
    get_attrition_timeline_sql,
)
from src.etl.cleaning import clean_employees_df
from src.etl.features import build_features
from src.etl.loader import load_to_database, run_etl_pipeline


def test_idempotent_database_load_and_sql_queries(
    sample_raw_df: pd.DataFrame, tmp_path
) -> None:
    """Verifica carga idempotente en SQLite y exactitud de las consultas SQL."""
    db_file = tmp_path / "test_pa.db"
    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")

    cleaned = clean_employees_df(sample_raw_df, reference_date=date(2026, 12, 1))
    featured = build_features(cleaned, reference_date=date(2026, 12, 1))

    # Primera carga
    emp_count_1, exit_count_1 = load_to_database(featured, engine=engine)
    # Segunda carga idempotente (no debe duplicar registros)
    emp_count_2, exit_count_2 = load_to_database(featured, engine=engine)

    assert emp_count_1 == len(featured)
    assert emp_count_2 == len(featured)
    assert exit_count_1 == int((featured["Es_baja"] == 1).sum())
    assert exit_count_2 == exit_count_1

    session_factory = get_session_factory(engine)
    with session_factory() as session:
        db_total = session.scalar(select(func.count(Employee.legajo)))
        db_exits = session.scalar(select(func.count(AttritionEvent.id)))
        assert db_total == len(featured)
        assert db_exits == exit_count_1

    # Verificar queries analíticas
    df_sql = fetch_employees_df(engine=engine)
    assert len(df_sql) == len(featured)

    area_summary = get_area_summary_sql(engine=engine)
    assert not area_summary.empty
    assert int(area_summary["total_historico"].sum()) == len(featured)
    assert int(area_summary["bajas"].sum()) == exit_count_1

    reasons_df = get_attrition_by_reason_sql(engine=engine)
    assert int(reasons_df["cantidad"].sum()) == exit_count_1

    timeline_df = get_attrition_timeline_sql(engine=engine)
    assert int(timeline_df["bajas"].sum()) == exit_count_1


def test_end_to_end_etl_pipeline(sample_raw_df: pd.DataFrame, tmp_path) -> None:
    """Ejecuta el pipeline completo CSV crudo -> CSV procesado -> SQLite."""
    raw_csv = tmp_path / "raw.csv"
    proc_csv = tmp_path / "processed.csv"
    db_file = tmp_path / "e2e.db"
    sample_raw_df.to_csv(raw_csv, index=False, encoding="utf-8-sig")

    result_df = run_etl_pipeline(
        raw_path=raw_csv,
        processed_path=proc_csv,
        database_url=f"sqlite:///{db_file.as_posix()}",
    )

    assert proc_csv.exists()
    assert db_file.exists()
    assert len(result_df) == len(sample_raw_df)
    loaded = pd.read_csv(proc_csv)
    assert len(loaded) == len(sample_raw_df)

