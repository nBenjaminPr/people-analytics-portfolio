"""Configuración centralizada del proyecto People Analytics.

Define rutas, parámetros reproducibles, rangos etarios y configuración
de base de datos (SQLite por defecto, migrable a PostgreSQL mediante DATABASE_URL).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
DATABASE_DIR: Path = DATA_DIR / "database"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

DEFAULT_DB_PATH: Path = DATABASE_DIR / "people_analytics.db"
DEFAULT_RAW_FILE: Path = RAW_DATA_DIR / "employees_synthetic_raw.csv"
DEFAULT_PROCESSED_FILE: Path = PROCESSED_DATA_DIR / "employees_processed.csv"

AGE_BINS: tuple[int, ...] = (18, 25, 35, 45, 55, 120)
AGE_LABELS: tuple[str, ...] = ("18-24", "25-34", "35-44", "45-54", "55+")


@dataclass(frozen=True)
class Settings:
    """Parámetros inmutables de ejecución del pipeline y la aplicación."""

    project_root: Path = PROJECT_ROOT
    raw_data_path: Path = DEFAULT_RAW_FILE
    processed_data_path: Path = DEFAULT_PROCESSED_FILE
    database_url: str = os.getenv(
        "DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"
    )
    random_seed: int = int(os.getenv("RANDOM_SEED", "42"))
    reference_date: date = date(2026, 12, 1)
    default_n_employees: int = 850
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    def ensure_directories(self) -> None:
        """Crea los directorios necesarios si aún no existen."""
        for directory in (
            RAW_DATA_DIR,
            PROCESSED_DATA_DIR,
            DATABASE_DIR,
            LOGS_DIR,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Devuelve la instancia de configuración y asegura los directorios base."""
    settings = Settings()
    settings.ensure_directories()
    return settings

