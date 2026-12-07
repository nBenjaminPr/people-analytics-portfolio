"""Configuración centralizada de logging estructurado."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from src.config import LOGS_DIR


def get_logger(
    name: str,
    level: str = "INFO",
    log_to_file: bool = True,
    log_file: Path | None = None,
) -> logging.Logger:
    """Inicializa y devuelve un logger configurado con salida a consola y archivo.

    Args:
        name: Nombre del logger (usualmente ``__name__``).
        level: Nivel de severidad (DEBUG, INFO, WARNING, ERROR).
        log_to_file: Si es True, persiste logs en ``logs/people_analytics.log``.
        log_file: Ruta opcional para sobreescribir el archivo de log.

    Returns:
        Instancia de ``logging.Logger`` sin handlers duplicados.
    """
    logger = logging.getLogger(name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_to_file:
        target_file = log_file or (LOGS_DIR / "people_analytics.log")
        target_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(target_file, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger

