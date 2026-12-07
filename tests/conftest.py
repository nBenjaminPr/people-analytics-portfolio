"""Fixtures compartidas para los tests de pytest."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.data_generation.synthetic_hr import generate_synthetic_employees


@pytest.fixture(scope="session")
def sample_raw_df() -> pd.DataFrame:
    """Genera un dataset sintético pequeño y reproducible para pruebas."""
    return generate_synthetic_employees(
        n_employees=120,
        seed=123,
        reference_date=date(2026, 12, 1),
    )

