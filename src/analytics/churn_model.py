"""Modelo predictivo de rotación (Random Forest) con explicabilidad global y local SHAP."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sqlalchemy import Engine, delete

from src.analytics.kpis import normalize_analytics_df
from src.database.models import ChurnPrediction, create_db_engine, get_session_factory, init_db
from src.logger import get_logger

logger = get_logger(__name__)

MODEL_VERSION: str = "rf-shap-v1.0"

NUMERIC_FEATURES: tuple[str, ...] = (
    "edad",
    "salario_mensual_usd",
    "compa_ratio",
    "meses_desde_ultimo_aumento",
    "performance_score",
    "satisfaccion_enps",
    "antiguedad_meses",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "area",
    "seniority",
    "modalidad",
    "nivel_educativo",
    "rango",
)

FRIENDLY_LABELS: dict[str, str] = {
    "edad": "Edad",
    "salario_mensual_usd": "Salario mensual USD",
    "compa_ratio": "Compa-ratio salarial",
    "meses_desde_ultimo_aumento": "Meses sin aumento",
    "performance_score": "Desempeño",
    "satisfaccion_enps": "Satisfacción eNPS",
    "antiguedad_meses": "Antigüedad (meses)",
}


@dataclass(frozen=True)
class ModelMetrics:
    """Métricas de desempeño y validación cruzada del modelo de rotación."""

    roc_auc: float
    pr_auc: float
    f1: float
    precision: float
    recall: float
    cv_roc_auc_mean: float
    n_train: int
    n_test: int


@dataclass
class ChurnModelArtifacts:
    """Contenedor de pipeline entrenado, métricas y explicador SHAP."""

    pipeline: Pipeline
    feature_names: list[str]
    metrics: ModelMetrics
    global_importance: pd.DataFrame
    model_version: str = MODEL_VERSION


def _get_shap_module() -> Any:
    """Importa SHAP bajo demanda para explicabilidad sin acoplar la carga del módulo."""
    try:
        import shap
    except ImportError as exc:
        raise ModuleNotFoundError(
            "No se encontró el módulo 'shap', necesario para calcular explicabilidad del modelo. "
            "Ejecutá la aplicación dentro del entorno virtual (.venv) o instalá las dependencias "
            "con 'pip install -r requirements.txt'."
        ) from exc
    return shap


def _clean_feature_name(raw_name: str) -> str:
    clean = raw_name.replace("num__", "").replace("cat__", "")
    if clean in FRIENDLY_LABELS:
        return FRIENDLY_LABELS[clean]
    for cat in CATEGORICAL_FEATURES:
        prefix = f"{cat}_"
        if clean.startswith(prefix):
            val = clean[len(prefix) :]
            return f"{cat.capitalize()}: {val}"
    return clean


def _extract_positive_class_shap(raw_shap: object) -> np.ndarray:
    """Normaliza la salida de TreeExplainer para obtener matriz 2D de clase positiva (Baja=1)."""
    if isinstance(raw_shap, list):
        return np.asarray(raw_shap[1], dtype=float)
    arr = np.asarray(raw_shap, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def _assign_risk_tier(prob: float) -> str:
    if prob >= 0.60:
        return "Alto"
    if prob >= 0.35:
        return "Medio"
    return "Bajo"


def _build_pipeline(seed: int) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), list(NUMERIC_FEATURES)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
    )
    classifier = RandomForestClassifier(
        n_estimators=220,
        max_depth=6,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


def train_churn_model(
    df: pd.DataFrame,
    seed: int = 42,
    test_size: float = 0.25,
) -> ChurnModelArtifacts:
    """Entrena un modelo predictivo de rotación y calcula importancia global SHAP.

    Args:
        df: Dataset procesado con features y variable objetivo ``es_baja``.
        seed: Semilla aleatoria reproducible.
        test_size: Proporción del conjunto de validación hold-out.

    Returns:
        ``ChurnModelArtifacts`` con el pipeline ajustado, métricas e importancia SHAP.
    """
    data = normalize_analytics_df(df)
    feature_cols = list(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    X = data[feature_cols].copy()
    y = data["es_baja"].astype(int)

    if y.nunique() < 2:
        raise ValueError(
            "La variable objetivo 'es_baja' necesita ambas clases (0 y 1) para entrenar."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    pipeline = _build_pipeline(seed)
    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    # Validación cruzada estratificada sobre todo el dataset
    n_splits = min(5, int(y.value_counts().min()))
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        cv_scores = cross_val_score(
            _build_pipeline(seed), X, y, cv=cv, scoring="roc_auc"
        )
        cv_roc_mean = float(cv_scores.mean())
    else:
        cv_roc_mean = float(roc_auc_score(y_test, y_prob))

    metrics = ModelMetrics(
        roc_auc=round(float(roc_auc_score(y_test, y_prob)), 4),
        pr_auc=round(float(average_precision_score(y_test, y_prob)), 4),
        f1=round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        precision=round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        recall=round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        cv_roc_auc_mean=round(cv_roc_mean, 4),
        n_train=len(X_train),
        n_test=len(X_test),
    )

    # Explicabilidad global SHAP sobre el conjunto de test
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    clf: RandomForestClassifier = pipeline.named_steps["classifier"]
    X_test_transformed = preprocessor.transform(X_test)
    raw_names = list(preprocessor.get_feature_names_out())
    friendly_names = [_clean_feature_name(n) for n in raw_names]

    shap = _get_shap_module()
    explainer = shap.TreeExplainer(clf)
    shap_values = _extract_positive_class_shap(explainer.shap_values(X_test_transformed))
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    global_importance = (
        pd.DataFrame(
            {
                "feature": friendly_names,
                "mean_abs_shap": np.round(mean_abs_shap, 5),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    logger.info(
        "Modelo entrenado (%s): ROC-AUC=%.4f | CV-AUC=%.4f | PR-AUC=%.4f.",
        MODEL_VERSION,
        metrics.roc_auc,
        metrics.cv_roc_auc_mean,
        metrics.pr_auc,
    )
    return ChurnModelArtifacts(
        pipeline=pipeline,
        feature_names=friendly_names,
        metrics=metrics,
        global_importance=global_importance,
    )


def score_active_employees(
    artifacts: ChurnModelArtifacts,
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calcula probabilidad de fuga y drivers SHAP individuales para empleados activos.

    Returns:
        Tupla ``(scored_df, shap_matrix_df)`` con predicciones y contribuciones SHAP.
    """
    data = normalize_analytics_df(df)
    activos = data[data["estado"] == "Activo"].copy().reset_index(drop=True)
    if activos.empty:
        raise ValueError("No hay colaboradores activos para puntuar.")

    feature_cols = list(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    X_active = activos[feature_cols].copy()

    probs = artifacts.pipeline.predict_proba(X_active)[:, 1]
    preprocessor: ColumnTransformer = artifacts.pipeline.named_steps["preprocessor"]
    clf: RandomForestClassifier = artifacts.pipeline.named_steps["classifier"]

    X_transformed = preprocessor.transform(X_active)
    shap = _get_shap_module()
    explainer = shap.TreeExplainer(clf)
    shap_matrix = _extract_positive_class_shap(explainer.shap_values(X_transformed))

    top_1: list[str] = []
    top_2: list[str] = []
    top_3: list[str] = []

    for row_vals in shap_matrix:
        order = np.argsort(np.abs(row_vals))[::-1][:3]
        formatted: list[str] = []
        for idx in order:
            direction = "+riesgo" if row_vals[idx] >= 0 else "-riesgo"
            formatted.append(
                f"{artifacts.feature_names[idx]} ({direction}: {row_vals[idx]:+.3f})"
            )
        while len(formatted) < 3:
            formatted.append("")
        top_1.append(formatted[0])
        top_2.append(formatted[1])
        top_3.append(formatted[2])

    scored_df = pd.DataFrame(
        {
            "legajo": activos["legajo"],
            "nombre": activos["nombre"],
            "area": activos["area"],
            "puesto": activos["puesto"],
            "seniority": activos["seniority"],
            "modalidad": activos["modalidad"],
            "salario_mensual_usd": activos["salario_mensual_usd"],
            "compa_ratio": activos["compa_ratio"],
            "meses_desde_ultimo_aumento": activos["meses_desde_ultimo_aumento"],
            "satisfaccion_enps": activos["satisfaccion_enps"],
            "churn_probability": np.round(probs, 4),
            "risk_tier": [_assign_risk_tier(float(p)) for p in probs],
            "top_driver_1": top_1,
            "top_driver_2": top_2,
            "top_driver_3": top_3,
            "model_version": artifacts.model_version,
        }
    ).sort_values("churn_probability", ascending=False).reset_index(drop=True)

    shap_df = pd.DataFrame(shap_matrix, columns=artifacts.feature_names)
    shap_df.insert(0, "legajo", activos["legajo"].values)

    logger.info(
        "Scoring completado sobre %d activos | Riesgo Alto: %d | Medio: %d | Bajo: %d.",
        len(scored_df),
        int((scored_df["risk_tier"] == "Alto").sum()),
        int((scored_df["risk_tier"] == "Medio").sum()),
        int((scored_df["risk_tier"] == "Bajo").sum()),
    )
    return scored_df, shap_df


def save_predictions_to_db(
    scored_df: pd.DataFrame,
    engine: Engine | None = None,
    replace_existing: bool = True,
) -> int:
    """Persiste las predicciones de riesgo y drivers SHAP en ``churn_predictions``."""
    db_engine = engine or create_db_engine()
    init_db(db_engine)
    session_factory = get_session_factory(db_engine)
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)

    rows = [
        ChurnPrediction(
            legajo=str(row["legajo"]),
            model_version=str(row["model_version"]),
            churn_probability=float(row["churn_probability"]),
            risk_tier=str(row["risk_tier"]),
            top_driver_1=str(row["top_driver_1"]),
            top_driver_2=str(row["top_driver_2"]),
            top_driver_3=str(row["top_driver_3"]),
            scored_at=now_utc,
        )
        for _, row in scored_df.iterrows()
    ]

    with session_factory() as session:
        with session.begin():
            if replace_existing:
                session.execute(delete(ChurnPrediction))
            session.add_all(rows)

    logger.info(
        "Se guardaron %d predicciones de riesgo en la tabla churn_predictions.",
        len(rows),
    )
    return len(rows)

