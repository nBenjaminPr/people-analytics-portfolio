"""Pruebas unitarias para el generador sintético de RRHH."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.config import AGE_LABELS
from src.data_generation.synthetic_hr import (
    assign_age_band,
    compute_age,
    generate_synthetic_employees,
    save_synthetic_dataset,
)

EXPECTED_COLUMNS: set[str] = {
    "Legajo",
    "Nombre",
    "Área",
    "Fecha_ingreso",
    "Puesto",
    "Estado",
    "Fecha_nac",
    "Edad",
    "Rango",
    "Nivel_educativo",
    "Fecha_baja",
    "Motivo",
    "Género",
    "Seniority",
    "Modalidad",
    "Pais",
    "Salario_mensual_USD",
    "Meses_desde_ultimo_aumento",
    "Performance_score",
    "Satisfaccion_eNPS",
    "Manager_id",
}


def test_schema_and_row_count(sample_raw_df: pd.DataFrame) -> None:
    """Verifica columnas esperadas, unicidad de Legajo y cantidad de filas."""
    assert len(sample_raw_df) == 120
    assert EXPECTED_COLUMNS.issubset(set(sample_raw_df.columns))
    assert sample_raw_df["Legajo"].is_unique
    assert sample_raw_df["Nombre"].notna().all()


def test_reproducibility() -> None:
    """Misma semilla y fecha de corte deben producir datasets idénticos."""
    df_a = generate_synthetic_employees(
        n_employees=60, seed=99, reference_date=date(2026, 12, 1)
    )
    df_b = generate_synthetic_employees(
        n_employees=60, seed=99, reference_date=date(2026, 12, 1)
    )
    pd.testing.assert_frame_equal(df_a, df_b)


def test_status_and_exit_consistency(sample_raw_df: pd.DataFrame) -> None:
    """Los activos no tienen Fecha_baja/Motivo y las bajas tienen fechas válidas."""
    activos = sample_raw_df[sample_raw_df["Estado"] == "Activo"]
    bajas = sample_raw_df[sample_raw_df["Estado"] == "Baja"]

    assert not activos.empty
    assert not bajas.empty
    assert activos["Fecha_baja"].isna().all()
    assert activos["Motivo"].isna().all()

    assert bajas["Fecha_baja"].notna().all()
    assert bajas["Motivo"].notna().all()
    assert (bajas["Fecha_baja"] > bajas["Fecha_ingreso"]).all()


def test_age_and_age_band_validity(sample_raw_df: pd.DataFrame) -> None:
    """Las edades y rangos etarios deben ser consistentes."""
    assert (sample_raw_df["Edad"] >= 18).all()
    assert (sample_raw_df["Edad"] <= 70).all()
    assert set(sample_raw_df["Rango"].unique()).issubset(set(AGE_LABELS))

    assert compute_age(date(1995, 12, 10), date(2026, 12, 1)) == 30
    assert assign_age_band(24) == "18-24"
    assert assign_age_band(34) == "25-34"
    assert assign_age_band(58) == "55+"


def test_invalid_n_employees_raises() -> None:
    """Debe fallar explícitamente ante un tamaño de nómina inválido."""
    with pytest.raises(ValueError, match="mayor que 0"):
        generate_synthetic_employees(n_employees=0)


def test_role_seniority_coherence(sample_raw_df: pd.DataFrame) -> None:
    """Perfiles Junior/Semi-Senior no deben tener puestos de liderazgo/arquitectura."""
    junior_semi = sample_raw_df[
        sample_raw_df["Seniority"].isin(["Trainee/Junior", "Semi-Senior"])
    ]
    assert not junior_semi["Puesto"].isin(["Tech Lead", "Cloud Architect"]).any()


def test_save_synthetic_dataset(tmp_path) -> None:
    """Verifica persistencia en CSV con codificación UTF-8."""
    output = tmp_path / "raw_test.csv"
    saved = save_synthetic_dataset(output_path=output, n_employees=50, seed=7)
    assert saved.exists()
    loaded = pd.read_csv(saved)
    assert len(loaded) == 50

