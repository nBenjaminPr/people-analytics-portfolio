"""Orquestador end-to-end del pipeline de People Analytics y HR Tech."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from src.analytics.churn_model import (
    ChurnModelArtifacts,
    save_predictions_to_db,
    score_active_employees,
    train_churn_model,
)
from src.analytics.kpis import ExecutiveKPIs, compute_executive_kpis
from src.analytics.survival import (
    CoxModelResult,
    compute_retention_milestones,
    fit_cox_proportional_hazards,
)
from src.config import Settings, get_settings
from src.data_generation.synthetic_hr import save_synthetic_dataset
from src.database.models import create_db_engine
from src.etl.loader import run_etl_pipeline
from src.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class PipelineSummary:
    """Resumen consolidado tras ejecutar el flujo completo end-to-end."""

    kpis: ExecutiveKPIs
    retention_milestones: dict[int, float]
    cox_result: CoxModelResult
    model_artifacts: ChurnModelArtifacts
    predictions_saved: int


def run_full_pipeline(
    regenerate_raw: bool = False,
    n_employees: int | None = None,
    seed: int | None = None,
    raw_path: Path | None = None,
    processed_path: Path | None = None,
    database_url: str | None = None,
) -> PipelineSummary:
    """Ejecuta generación (opcional), ETL, KPIs, Supervivencia y ML + SHAP."""
    settings: Settings = get_settings()
    target_raw = raw_path or settings.raw_data_path
    target_proc = processed_path or settings.processed_data_path
    db_url = database_url or settings.database_url
    used_seed = seed if seed is not None else settings.random_seed

    if regenerate_raw or not target_raw.exists():
        save_synthetic_dataset(
            output_path=target_raw,
            n_employees=n_employees or settings.default_n_employees,
            seed=used_seed,
        )

    processed_df = run_etl_pipeline(
        raw_path=target_raw,
        processed_path=target_proc,
        database_url=db_url,
    )

    kpis = compute_executive_kpis(processed_df)
    milestones = compute_retention_milestones(processed_df)
    cox_result = fit_cox_proportional_hazards(processed_df)

    artifacts = train_churn_model(processed_df, seed=used_seed)
    scored_df, _ = score_active_employees(artifacts, processed_df)
    engine = create_db_engine(db_url)
    predictions_saved = save_predictions_to_db(scored_df, engine=engine)

    logger.info(
        "Pipeline finalizado | Activos: %d | Rotación: %.2f%% | Retención 12m: %.2f%% | "
        "Cox C-index: %.4f | ML ROC-AUC: %.4f | Predicciones guardadas: %d",
        kpis.headcount_activo,
        kpis.tasa_rotacion_global_pct,
        milestones.get(12, 0.0),
        cox_result.concordance_index,
        artifacts.metrics.roc_auc,
        predictions_saved,
    )

    return PipelineSummary(
        kpis=kpis,
        retention_milestones=milestones,
        cox_result=cox_result,
        model_artifacts=artifacts,
        predictions_saved=predictions_saved,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ejecuta el pipeline completo de People Analytics."
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenera el dataset sintético crudo antes de ejecutar el ETL.",
    )
    parser.add_argument("--n-employees", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_full_pipeline(
        regenerate_raw=args.regenerate,
        n_employees=args.n_employees,
        seed=args.seed,
    )

