"""Extracción, normalización y validación de calidad de datos de RRHH."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from src.config import get_settings
from src.data_generation.synthetic_hr import assign_age_band, compute_age
from src.logger import get_logger

logger = get_logger(__name__)

COLUMN_ALIASES: dict[str, str] = {
    "Fecha de nac.": "Fecha_nac",
    "Fecha de nacimiento": "Fecha_nac",
    "Nivel educativo": "Nivel_educativo",
    "Area": "Área",
    "Genero": "Género",
}

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Legajo",
    "Nombre",
    "Área",
    "Fecha_ingreso",
    "Puesto",
    "Estado",
    "Fecha_nac",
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
)

STRING_COLUMNS: tuple[str, ...] = (
    "Legajo",
    "Nombre",
    "Área",
    "Puesto",
    "Estado",
    "Nivel_educativo",
    "Motivo",
    "Género",
    "Seniority",
    "Modalidad",
    "Pais",
    "Manager_id",
)

VALID_STATUSES: frozenset[str] = frozenset({"Activo", "Baja"})


class DataValidationError(ValueError):
    """Error lanzado cuando el dataset incumple reglas críticas de esquema o negocio."""


def extract_raw_csv(csv_path: Path | None = None) -> pd.DataFrame:
    """Lee el archivo CSV crudo de nómina desde disco (soporta ',' y ';')."""
    target = csv_path or get_settings().raw_data_path
    if not target.exists():
        raise FileNotFoundError(f"No se encontró el archivo fuente: {target}")
    df = pd.read_csv(target, sep=None, engine="python", encoding="utf-8-sig")
    logger.info("Extracción completada desde %s (%d filas).", target, len(df))
    return df


def _parse_date_column(
    series: pd.Series,
    col_name: str,
    allow_nulls: bool,
    is_birth_date: bool = False,
    reference_date: date | None = None,
) -> pd.Series:
    """Parsea fechas soportando ISO (YYYY-MM-DD) y formatos Excel LatAm (DD/MM/YYYY, DD/MM/YY)."""
    non_null_mask = series.notna() & (series.astype(str).str.strip() != "")
    if not non_null_mask.any():
        if not allow_nulls:
            raise DataValidationError(
                f"La columna '{col_name}' contiene {len(series)} fechas inválidas o nulas."
            )
        return pd.Series([None] * len(series), index=series.index, dtype="object")

    # Si ya vienen como objetos date/datetime en memoria
    sample_non_null = series[non_null_mask].iloc[0]
    if isinstance(sample_non_null, date):
        parsed = pd.to_datetime(series, errors="coerce")
    else:
        cleaned_str = series.astype(str).str.strip()
        parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d/%m/%y"):
            remaining = non_null_mask & parsed.isna()
            if not remaining.any():
                break
            parsed.loc[remaining] = pd.to_datetime(
                cleaned_str.loc[remaining], format=fmt, errors="coerce"
            )
        still_remaining = non_null_mask & parsed.isna()
        if still_remaining.any():
            parsed.loc[still_remaining] = pd.to_datetime(
                cleaned_str.loc[still_remaining], dayfirst=True, errors="coerce"
            )

    invalid_mask = non_null_mask & parsed.isna()
    if invalid_mask.any() or (not allow_nulls and parsed.isna().any()):
        bad_count = int((invalid_mask if allow_nulls else parsed.isna()).sum())
        raise DataValidationError(
            f"La columna '{col_name}' contiene {bad_count} fechas inválidas o nulas."
        )

    dates = parsed.dt.date.where(parsed.notna(), None)

    if is_birth_date and reference_date is not None:
        cutoff_year = reference_date.year - 16
        dates = dates.apply(
            lambda d: date(d.year - 100, d.month, d.day)
            if isinstance(d, date) and d.year > cutoff_year
            else d
        )
    return dates


def clean_employees_df(
    raw_df: pd.DataFrame,
    reference_date: date | None = None,
) -> pd.DataFrame:
    """Normaliza tipos, valida invariantes de negocio y recalcula Edad y Rango.

    Args:
        raw_df: DataFrame crudo proveniente de CSV o generador.
        reference_date: Fecha de corte para recalcular edades de activos.

    Returns:
        DataFrame limpio y validado, listo para feature engineering.
    """
    if raw_df.empty:
        raise DataValidationError("El dataset de entrada está vacío.")

    ref_date = reference_date or get_settings().reference_date
    df = raw_df.copy()

    # Normalizar nombres de columnas alternativos (ej. 'Fecha de nac.')
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={k: v for k, v in COLUMN_ALIASES.items() if k in df.columns})

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DataValidationError(
            f"Faltan columnas obligatorias en el dataset: {missing_cols}"
        )

    # Limpieza de espacios en columnas de texto
    for col in STRING_COLUMNS:
        if col in df.columns:
            df[col] = df[col].apply(
                lambda val: val.strip()
                if isinstance(val, str) and val.strip() != ""
                else (None if pd.isna(val) or str(val).strip() == "" else str(val).strip())
            )

    # Validar y deduplicar Legajo
    if df["Legajo"].isna().any():
        raise DataValidationError("Existen registros con 'Legajo' nulo.")

    dup_count = int(df.duplicated(subset=["Legajo"]).sum())
    if dup_count > 0:
        logger.warning(
            "Se detectaron %d legajos duplicados; se conserva la primera ocurrencia.",
            dup_count,
        )
        df = df.drop_duplicates(subset=["Legajo"], keep="first").reset_index(drop=True)

    # Normalizar y validar Estado
    df["Estado"] = df["Estado"].str.capitalize()
    invalid_statuses = set(df["Estado"].dropna().unique()) - VALID_STATUSES
    if invalid_statuses:
        raise DataValidationError(
            f"Valores de Estado no permitidos: {sorted(invalid_statuses)}"
        )

    # Parseo de fechas
    df["Fecha_ingreso"] = _parse_date_column(
        df["Fecha_ingreso"], "Fecha_ingreso", allow_nulls=False
    )
    df["Fecha_nac"] = _parse_date_column(
        df["Fecha_nac"],
        "Fecha_nac",
        allow_nulls=False,
        is_birth_date=True,
        reference_date=ref_date,
    )
    df["Fecha_baja"] = _parse_date_column(
        df["Fecha_baja"], "Fecha_baja", allow_nulls=True
    )

    # Reglas de consistencia Activo vs Baja
    activos_mask = df["Estado"] == "Activo"
    bajas_mask = df["Estado"] == "Baja"

    df.loc[activos_mask, "Fecha_baja"] = None
    df.loc[activos_mask, "Motivo"] = None

    if df.loc[bajas_mask, "Fecha_baja"].isna().any():
        raise DataValidationError(
            "Existen registros con Estado='Baja' sin Fecha_baja válida."
        )

    invalid_exit_dates = df.loc[bajas_mask].apply(
        lambda r: r["Fecha_baja"] <= r["Fecha_ingreso"], axis=1
    )
    if invalid_exit_dates.any():
        raise DataValidationError(
            "Se encontraron bajas con Fecha_baja anterior o igual a Fecha_ingreso."
        )

    df.loc[bajas_mask, "Motivo"] = df.loc[bajas_mask, "Motivo"].fillna(
        "Sin especificar"
    )

    # Coerción numérica explícita
    numeric_int_cols = [
        "Salario_mensual_USD",
        "Meses_desde_ultimo_aumento",
        "Satisfaccion_eNPS",
    ]
    for col in numeric_int_cols:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)
    df["Performance_score"] = pd.to_numeric(
        df["Performance_score"], errors="raise"
    ).astype(float)

    if (df["Salario_mensual_USD"] <= 0).any():
        raise DataValidationError("Salario_mensual_USD debe ser positivo.")

    # Recalcular Edad y Rango para garantizar consistencia 100% con Fecha_nac
    df["Edad"] = df.apply(
        lambda r: compute_age(
            r["Fecha_nac"],
            r["Fecha_baja"] if r["Estado"] == "Baja" else ref_date,
        ),
        axis=1,
    ).astype(int)
    df["Rango"] = df["Edad"].apply(assign_age_band)

    if "Manager_id" not in df.columns:
        df["Manager_id"] = None

    logger.info(
        "Limpieza y validación completada: %d registros válidos (%d Activos, %d Bajas).",
        len(df),
        int(activos_mask.sum()),
        int(bajas_mask.sum()),
    )
    return df
