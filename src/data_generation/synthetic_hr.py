"""Generador de dataset sintético de People Analytics para una empresa IT remota.

Produce una nómina ficticia y anonimizada con todas las columnas base de RRHH
y variables adicionales de contexto IT remoto, incorporando patrones estadísticos
realistas de rotación para habilitar análisis de supervivencia y ML explicable.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

from src.config import AGE_BINS, AGE_LABELS, Settings, get_settings
from src.logger import get_logger

logger = get_logger(__name__)

AREA_ROLES: dict[str, list[str]] = {
    "Ingeniería de Software": [
        "Backend Developer",
        "Frontend Developer",
        "Fullstack Developer",
        "Tech Lead",
    ],
    "Data & Analytics": [
        "Data Engineer",
        "Data Analyst",
        "Analytics Engineer",
        "Data Scientist",
    ],
    "Producto & Diseño": [
        "Product Manager",
        "UX/UI Designer",
        "Product Designer",
        "Product Owner",
    ],
    "Infraestructura & Cloud": [
        "DevOps Engineer",
        "SRE",
        "Cloud Architect",
        "Security Engineer",
    ],
    "QA & Automation": [
        "QA Analyst",
        "QA Automation Engineer",
        "SDET",
    ],
    "People & Cultura": [
        "IT Recruiter",
        "People Partner",
        "People Analytics Specialist",
        "Compensation & Benefits Analyst",
    ],
    "Comercial & Customer Success": [
        "Account Executive",
        "Customer Success Manager",
        "Solutions Consultant",
    ],
}

AREA_WEIGHTS: dict[str, float] = {
    "Ingeniería de Software": 0.34,
    "Data & Analytics": 0.16,
    "Producto & Diseño": 0.12,
    "Infraestructura & Cloud": 0.12,
    "QA & Automation": 0.10,
    "People & Cultura": 0.08,
    "Comercial & Customer Success": 0.08,
}

SENIORITY_LEVELS: tuple[str, ...] = (
    "Trainee/Junior",
    "Semi-Senior",
    "Senior",
    "Lead/Staff",
)
SENIORITY_WEIGHTS: tuple[float, ...] = (0.20, 0.36, 0.32, 0.12)

BASE_SALARY_USD: dict[str, tuple[int, int]] = {
    "Trainee/Junior": (1300, 2100),
    "Semi-Senior": (2400, 3800),
    "Senior": (4000, 6200),
    "Lead/Staff": (6000, 8800),
}

AREA_SALARY_MULTIPLIER: dict[str, float] = {
    "Ingeniería de Software": 1.08,
    "Data & Analytics": 1.06,
    "Infraestructura & Cloud": 1.10,
    "Producto & Diseño": 0.98,
    "QA & Automation": 0.94,
    "People & Cultura": 0.86,
    "Comercial & Customer Success": 0.95,
}

EDUCATION_LEVELS: tuple[str, ...] = (
    "Secundario completo",
    "Terciario / Tecnicatura",
    "Universitario en curso",
    "Universitario completo",
    "Posgrado / Maestría",
)
EDUCATION_WEIGHTS: tuple[float, ...] = (0.05, 0.16, 0.22, 0.42, 0.15)

GENDERS: tuple[str, ...] = (
    "Femenino",
    "Masculino",
    "No binario",
    "Prefiere no responder",
)
GENDER_WEIGHTS: tuple[float, ...] = (0.41, 0.54, 0.03, 0.02)

MODALITIES: tuple[str, ...] = ("Remoto", "Híbrido", "Presencial")
MODALITY_WEIGHTS: tuple[float, ...] = (0.72, 0.21, 0.07)

COUNTRIES: tuple[str, ...] = (
    "Argentina",
    "Colombia",
    "México",
    "Uruguay",
    "Chile",
    "España",
)
COUNTRY_WEIGHTS: tuple[float, ...] = (0.42, 0.18, 0.16, 0.09, 0.08, 0.07)

ATTRITION_REASONS: tuple[str, ...] = (
    "Renuncia - Mejor oferta salarial",
    "Renuncia - Crecimiento profesional",
    "Renuncia - Desajuste cultural / liderazgo",
    "Renuncia - Modalidad / flexibilidad",
    "Desvinculación por desempeño",
    "Reestructuración",
)


def compute_age(birth_date: date, as_of_date: date) -> int:
    """Calcula la edad exacta en años cumplidos a una fecha de corte."""
    years = as_of_date.year - birth_date.year
    if (as_of_date.month, as_of_date.day) < (birth_date.month, birth_date.day):
        years -= 1
    return years


def assign_age_band(age: int) -> str:
    """Asigna el rango etario estándar a partir de la edad en años."""
    for lower, upper, label in zip(AGE_BINS[:-1], AGE_BINS[1:], AGE_LABELS):
        if lower <= age < upper:
            return label
    return AGE_LABELS[-1]


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_employees(
    n_employees: int = 850,
    seed: int = 42,
    reference_date: date | None = None,
) -> pd.DataFrame:
    """Genera un DataFrame sintético de empleados con patrones realistas de rotación.

    Args:
        n_employees: Cantidad total de registros (activos + bajas históricas).
        seed: Semilla aleatoria para reproducibilidad completa.
        reference_date: Fecha de corte de la foto de nómina.

    Returns:
        DataFrame con esquema estándar de People Analytics.
    """
    if n_employees <= 0:
        raise ValueError("n_employees debe ser mayor que 0.")

    settings = get_settings()
    ref_date = reference_date or settings.reference_date

    rng = np.random.default_rng(seed)
    fake = Faker(["es_AR", "es_MX", "es_ES"])
    Faker.seed(seed)
    fake.seed_instance(seed)

    logger.info(
        "Iniciando generación sintética de %d empleados (seed=%d, fecha_corte=%s).",
        n_employees,
        seed,
        ref_date.isoformat(),
    )

    areas = list(AREA_WEIGHTS.keys())
    area_probs = list(AREA_WEIGHTS.values())

    start_hire = date(2019, 1, 1)
    max_hire = ref_date - timedelta(days=45)
    hire_span_days = (max_hire - start_hire).days

    records: list[dict[str, object]] = []
    chosen_areas = rng.choice(areas, size=n_employees, p=area_probs)
    chosen_seniorities = rng.choice(
        SENIORITY_LEVELS, size=n_employees, p=SENIORITY_WEIGHTS
    )
    chosen_education = rng.choice(
        EDUCATION_LEVELS, size=n_employees, p=EDUCATION_WEIGHTS
    )
    chosen_genders = rng.choice(GENDERS, size=n_employees, p=GENDER_WEIGHTS)
    chosen_modalities = rng.choice(
        MODALITIES, size=n_employees, p=MODALITY_WEIGHTS
    )
    chosen_countries = rng.choice(
        COUNTRIES, size=n_employees, p=COUNTRY_WEIGHTS
    )

    for idx in range(n_employees):
        legajo = f"LEG-{1001 + idx}"
        area = str(chosen_areas[idx])
        seniority = str(chosen_seniorities[idx])
        gender = str(chosen_genders[idx])
        modality = str(chosen_modalities[idx])
        country = str(chosen_countries[idx])
        education = str(chosen_education[idx])

        # Nombre acorde al género cuando aplica
        if gender == "Femenino":
            nombre = f"{fake.first_name_female()} {fake.last_name()}"
        elif gender == "Masculino":
            nombre = f"{fake.first_name_male()} {fake.last_name()}"
        else:
            nombre = f"{fake.first_name_nonbinary()} {fake.last_name()}"

        # Puesto coherente con Área y Seniority
        role_pool = AREA_ROLES[area]
        if seniority == "Lead/Staff" and "Tech Lead" in role_pool:
            puesto = "Tech Lead"
        elif seniority in ("Trainee/Junior", "Semi-Senior"):
            ic_roles = [r for r in role_pool if r not in ("Tech Lead", "Cloud Architect")]
            puesto = str(rng.choice(ic_roles or role_pool))
        else:
            puesto = str(rng.choice(role_pool))

        # Fecha de ingreso (sesgo suave hacia contrataciones recientes 2022-2026)
        u_hire = float(rng.beta(1.6, 1.2))
        fecha_ingreso = start_hire + timedelta(days=int(u_hire * hire_span_days))

        # Fecha de nacimiento: asegura edad >= 19 al ingreso y entre 21 y 63 al corte
        min_birth_age_at_ref = max(21, compute_age(date(fecha_ingreso.year - 19, 1, 1), ref_date))
        seniority_age_floor = {
            "Trainee/Junior": 21,
            "Semi-Senior": 24,
            "Senior": 27,
            "Lead/Staff": 30,
        }[seniority]
        low_age = max(seniority_age_floor, min_birth_age_at_ref)
        target_age = int(
            np.clip(
                rng.normal(loc=low_age + 6.5, scale=5.5),
                low_age,
                62,
            )
        )
        birth_offset_days = int(rng.integers(0, 364))
        fecha_nac = date(
            ref_date.year - target_age, 1, 1
        ) + timedelta(days=birth_offset_days)
        if fecha_nac > ref_date - timedelta(days=365 * 20):
            fecha_nac = ref_date - timedelta(days=365 * 21)

        # Salario mensual USD correlacionado con seniority y área
        sal_low, sal_high = BASE_SALARY_USD[seniority]
        area_mult = AREA_SALARY_MULTIPLIER[area]
        raw_salary = rng.uniform(sal_low, sal_high) * area_mult
        salario_usd = int(round(raw_salary / 50.0) * 50)

        # Variables de clima y compensación que explican la rotación
        tenure_days_max = max(30, (ref_date - fecha_ingreso).days)
        meses_ultimo_aumento = int(
            np.clip(rng.gamma(shape=2.2, scale=4.5), 0, min(30, max(1, tenure_days_max // 30)))
        )
        performance_score = float(
            np.round(np.clip(rng.normal(loc=3.65, scale=0.65), 1.5, 5.0), 2)
        )
        # eNPS ligeramente afectado por atraso salarial y presencialidad forzada
        enps_base = rng.normal(loc=7.4, scale=1.6)
        if meses_ultimo_aumento > 14:
            enps_base -= 1.3
        if modality == "Presencial":
            enps_base -= 0.9
        elif modality == "Híbrido":
            enps_base -= 0.3
        satisfaccion_enps = int(np.clip(np.round(enps_base), 1, 10))

        # Probabilidad logística de baja (attrition) con señal realista
        midpoint_salary = ((sal_low + sal_high) / 2.0) * area_mult
        compa_ratio = salario_usd / midpoint_salary

        logit = -2.25
        logit += 0.11 * max(0, meses_ultimo_aumento - 10)
        logit -= 0.38 * (satisfaccion_enps - 6.5)
        logit += 1.9 * max(0.0, 0.95 - compa_ratio)
        logit += {"Remoto": -0.25, "Híbrido": 0.35, "Presencial": 0.95}[modality]
        if area in ("Ingeniería de Software", "Data & Analytics"):
            logit += 0.25
        if performance_score < 2.4:
            logit += 0.85
        if seniority == "Trainee/Junior" and tenure_days_max < 540:
            logit += 0.30

        prob_attrition = float(_sigmoid(logit))
        is_baja = bool(rng.random() < prob_attrition)

        if is_baja:
            estado = "Baja"
            # Fecha de baja estrictamente posterior a fecha_ingreso y <= ref_date
            min_exit_days = min(30, max(7, tenure_days_max - 1))
            if tenure_days_max <= min_exit_days:
                exit_days = max(1, tenure_days_max - 1)
            else:
                exit_days = int(rng.integers(min_exit_days, tenure_days_max + 1))
            fecha_baja: date | None = fecha_ingreso + timedelta(days=exit_days)
            if fecha_baja > ref_date:
                fecha_baja = ref_date

            # Motivo coherente con el perfil del colaborador
            if performance_score < 2.4:
                motivo: str | None = "Desvinculación por desempeño"
            elif modality != "Remoto" and rng.random() < 0.40:
                motivo = "Renuncia - Modalidad / flexibilidad"
            elif compa_ratio < 0.93 or meses_ultimo_aumento > 14:
                motivo = str(
                    rng.choice(
                        [
                            "Renuncia - Mejor oferta salarial",
                            "Renuncia - Crecimiento profesional",
                        ],
                        p=[0.70, 0.30],
                    )
                )
            elif satisfaccion_enps <= 4:
                motivo = "Renuncia - Desajuste cultural / liderazgo"
            else:
                motivo = str(
                    rng.choice(
                        ATTRITION_REASONS,
                        p=[0.35, 0.28, 0.14, 0.10, 0.06, 0.07],
                    )
                )
            edad = compute_age(fecha_nac, fecha_baja)
        else:
            estado = "Activo"
            fecha_baja = None
            motivo = None
            edad = compute_age(fecha_nac, ref_date)

        rango = assign_age_band(edad)

        records.append(
            {
                "Legajo": legajo,
                "Nombre": nombre,
                "Área": area,
                "Fecha_ingreso": fecha_ingreso,
                "Puesto": puesto,
                "Estado": estado,
                "Fecha_nac": fecha_nac,
                "Edad": edad,
                "Rango": rango,
                "Nivel_educativo": education,
                "Fecha_baja": fecha_baja,
                "Motivo": motivo,
                "Género": gender,
                "Seniority": seniority,
                "Modalidad": modality,
                "Pais": country,
                "Salario_mensual_USD": salario_usd,
                "Meses_desde_ultimo_aumento": meses_ultimo_aumento,
                "Performance_score": performance_score,
                "Satisfaccion_eNPS": satisfaccion_enps,
            }
        )

    df = pd.DataFrame(records)

    # Asignar Manager_id realista por Área (Lead/Staff o Senior de la misma área)
    df["Manager_id"] = _assign_managers(df, rng)

    attrition_rate = (df["Estado"] == "Baja").mean() * 100.0
    logger.info(
        "Dataset generado exitosamente: %d registros | Activos: %d | Bajas: %d (%.2f%%).",
        len(df),
        int((df["Estado"] == "Activo").sum()),
        int((df["Estado"] == "Baja").sum()),
        attrition_rate,
    )
    return df


def _assign_managers(df: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Asigna un Manager_id coherente dentro de cada área."""
    managers: list[str | None] = [None] * len(df)
    for area, group in df.groupby("Área"):
        leads = group[
            (group["Estado"] == "Activo")
            & (group["Seniority"].isin(["Lead/Staff", "Senior"]))
        ]["Legajo"].tolist()
        if not leads:
            leads = group["Legajo"].tolist()[:2]
        for idx, row in group.iterrows():
            legajo = str(row["Legajo"])
            if row["Seniority"] == "Lead/Staff" and legajo in leads[:2]:
                managers[int(idx)] = None
            else:
                candidates = [m for m in leads if m != legajo]
                managers[int(idx)] = (
                    str(rng.choice(candidates)) if candidates else None
                )
    return pd.Series(managers, index=df.index, dtype="object")


def save_synthetic_dataset(
    output_path: Path | None = None,
    n_employees: int | None = None,
    seed: int | None = None,
) -> Path:
    """Genera y persiste el dataset sintético en formato CSV UTF-8."""
    settings: Settings = get_settings()
    target_path = output_path or settings.raw_data_path
    target_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_employees(
        n_employees=n_employees or settings.default_n_employees,
        seed=seed if seed is not None else settings.random_seed,
        reference_date=settings.reference_date,
    )
    df.to_csv(target_path, index=False, encoding="utf-8-sig")
    logger.info("Dataset sintético guardado en: %s", target_path)
    return target_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Genera un dataset sintético de People Analytics para IT remoto."
    )
    parser.add_argument(
        "--n-employees",
        type=int,
        default=850,
        help="Cantidad de colaboradores sintéticos a generar (default: 850).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla aleatoria para reproducibilidad (default: 42).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Ruta de salida del archivo CSV.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    save_synthetic_dataset(
        output_path=args.output,
        n_employees=args.n_employees,
        seed=args.seed,
    )

