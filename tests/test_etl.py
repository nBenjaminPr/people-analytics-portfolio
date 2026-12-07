"""Pruebas unitarias para limpieza, validación e ingeniería de atributos ETL."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.etl.cleaning import DataValidationError, clean_employees_df, extract_raw_csv
from src.etl.features import (
    build_features,
    classify_attrition_category,
    classify_tenure_band,
)


def test_clean_normalizes_aliases_whitespace_and_recalculates_age(
    sample_raw_df: pd.DataFrame,
) -> None:
    """Normaliza alias de columnas, espacios y recalcula Edad y Rango."""
    dirty = sample_raw_df.copy()
    dirty = dirty.rename(
        columns={"Fecha_nac": "Fecha de nac.", "Nivel_educativo": "Nivel educativo"}
    )
    dirty.loc[0, "Nombre"] = "  Ana Prueba  "
    dirty.loc[0, "Edad"] = 999  # Edad corrupta que debe recalcularse

    cleaned = clean_employees_df(dirty, reference_date=date(2026, 12, 1))
    assert "Fecha_nac" in cleaned.columns
    assert "Nivel_educativo" in cleaned.columns
    assert cleaned.loc[0, "Nombre"] == "Ana Prueba"
    assert cleaned.loc[0, "Edad"] != 999
    assert 18 <= cleaned.loc[0, "Edad"] <= 70


def test_clean_deduplicates_legajo(sample_raw_df: pd.DataFrame) -> None:
    """Elimina legajos duplicados conservando la primera ocurrencia."""
    duplicated = pd.concat([sample_raw_df, sample_raw_df.iloc[[0]]], ignore_index=True)
    cleaned = clean_employees_df(duplicated, reference_date=date(2026, 12, 1))
    assert len(cleaned) == len(sample_raw_df)
    assert cleaned["Legajo"].is_unique


def test_clean_raises_on_missing_required_columns(
    sample_raw_df: pd.DataFrame,
) -> None:
    """Lanza DataValidationError si falta una columna obligatoria."""
    broken = sample_raw_df.drop(columns=["Puesto"])
    with pytest.raises(DataValidationError, match="Faltan columnas"):
        clean_employees_df(broken)


def test_clean_raises_on_baja_without_exit_date(
    sample_raw_df: pd.DataFrame,
) -> None:
    """Lanza DataValidationError si un registro Baja no tiene Fecha_baja."""
    broken = sample_raw_df.copy()
    baja_idx = broken[broken["Estado"] == "Baja"].index[0]
    broken.loc[baja_idx, "Fecha_baja"] = None
    with pytest.raises(DataValidationError, match="Fecha_baja"):
        clean_employees_df(broken)


def test_build_features_calculations(sample_raw_df: pd.DataFrame) -> None:
    """Verifica antigüedad, compa_ratio, es_baja, categoría de motivo y cohorte."""
    cleaned = clean_employees_df(sample_raw_df, reference_date=date(2026, 12, 1))
    featured = build_features(cleaned, reference_date=date(2026, 12, 1))

    expected_new_cols = {
        "Antiguedad_dias",
        "Antiguedad_meses",
        "Rango_antiguedad",
        "Compa_ratio",
        "Es_baja",
        "Categoria_motivo",
        "Cohorte_ingreso",
    }
    assert expected_new_cols.issubset(set(featured.columns))
    assert (featured["Antiguedad_dias"] >= 1).all()
    assert (featured["Compa_ratio"] > 0).all()
    assert set(featured["Es_baja"].unique()).issubset({0, 1})

    assert classify_tenure_band(3.5) == "< 6m"
    assert classify_tenure_band(9.0) == "6-12m"
    assert classify_tenure_band(18.0) == "1-2 años"
    assert classify_tenure_band(36.0) == "2-4 años"
    assert classify_tenure_band(60.0) == "4+ años"

    assert classify_attrition_category("Activo", None) is None
    assert classify_attrition_category("Baja", "Reestructuración") == "Involuntaria"
    assert (
        classify_attrition_category("Baja", "Renuncia - Mejor oferta salarial")
        == "Voluntaria"
    )


def test_extract_raw_csv_supports_semicolon_delimiter(
    sample_raw_df: pd.DataFrame, tmp_path
) -> None:
    """Soporta CSVs exportados desde Excel en español con separador ';' y fechas dd/mm/yy."""
    excel_df = sample_raw_df.copy()
    for col in ("Fecha_ingreso", "Fecha_nac", "Fecha_baja"):
        excel_df[col] = excel_df[col].apply(
            lambda d: d.strftime("%d/%m/%y") if pd.notna(d) else None
        )
    # Simular nacimiento en 1965 -> '15/05/65'
    excel_df.loc[0, "Fecha_nac"] = "15/05/65"

    semi_csv = tmp_path / "excel_es.csv"
    excel_df.to_csv(semi_csv, sep=";", index=False, encoding="utf-8-sig")
    extracted = extract_raw_csv(semi_csv)
    assert len(extracted) == len(sample_raw_df)
    assert "Legajo" in extracted.columns

    cleaned = clean_employees_df(extracted, reference_date=date(2026, 12, 1))
    assert cleaned.loc[0, "Fecha_nac"] == date(1965, 5, 15)
