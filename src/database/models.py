"""Modelos ORM en SQLAlchemy 2.0 y fábrica de sesiones/conexiones.

El esquema está diseñado para funcionar por defecto sobre SQLite local y
migrar sin cambios de código a PostgreSQL configurando ``DATABASE_URL``.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Optional

from sqlalchemy import (
    Date,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Integer,
    String,
    create_engine,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)

from src.config import get_settings


class Base(DeclarativeBase):
    """Clase base declarativa para todos los modelos del proyecto."""


class Employee(Base):
    """Tabla maestra de colaboradores con atributos base y features derivadas."""

    __tablename__ = "employees"

    legajo: Mapped[str] = mapped_column(String(20), primary_key=True)
    nombre: Mapped[str] = mapped_column(String(120), nullable=False)
    area: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    fecha_ingreso: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    puesto: Mapped[str] = mapped_column(String(100), nullable=False)
    estado: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    fecha_nac: Mapped[date] = mapped_column(Date, nullable=False)
    edad: Mapped[int] = mapped_column(Integer, nullable=False)
    rango: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    nivel_educativo: Mapped[str] = mapped_column(String(60), nullable=False)
    fecha_baja: Mapped[Optional[date]] = mapped_column(Date, nullable=True, index=True)
    motivo: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    genero: Mapped[str] = mapped_column(String(40), nullable=False)

    # Atributos complementarios IT remoto
    seniority: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    modalidad: Mapped[str] = mapped_column(String(30), nullable=False, index=True)
    pais: Mapped[str] = mapped_column(String(50), nullable=False)
    salario_mensual_usd: Mapped[int] = mapped_column(Integer, nullable=False)
    meses_desde_ultimo_aumento: Mapped[int] = mapped_column(Integer, nullable=False)
    performance_score: Mapped[float] = mapped_column(Float, nullable=False)
    satisfaccion_enps: Mapped[int] = mapped_column(Integer, nullable=False)
    manager_id: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)

    # Features derivadas (ETL)
    antiguedad_dias: Mapped[int] = mapped_column(Integer, nullable=False)
    antiguedad_meses: Mapped[float] = mapped_column(Float, nullable=False)
    rango_antiguedad: Mapped[str] = mapped_column(String(30), nullable=False)
    compa_ratio: Mapped[float] = mapped_column(Float, nullable=False)
    es_baja: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    categoria_motivo: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    cohorte_ingreso: Mapped[str] = mapped_column(String(10), nullable=False, index=True)

    attrition_event: Mapped[Optional["AttritionEvent"]] = relationship(
        back_populates="employee",
        uselist=False,
        cascade="all, delete-orphan",
    )
    predictions: Mapped[list["ChurnPrediction"]] = relationship(
        back_populates="employee",
        cascade="all, delete-orphan",
    )


class AttritionEvent(Base):
    """Tabla analítica normalizada de eventos de baja (rotación)."""

    __tablename__ = "attrition_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    legajo: Mapped[str] = mapped_column(
        String(20), ForeignKey("employees.legajo", ondelete="CASCADE"), unique=True
    )
    fecha_baja: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    anio_baja: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    mes_baja: Mapped[int] = mapped_column(Integer, nullable=False)
    motivo: Mapped[str] = mapped_column(String(120), nullable=False)
    categoria_motivo: Mapped[str] = mapped_column(String(30), nullable=False)
    antiguedad_meses_al_egreso: Mapped[float] = mapped_column(Float, nullable=False)
    area: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    seniority: Mapped[str] = mapped_column(String(40), nullable=False)

    employee: Mapped["Employee"] = relationship(back_populates="attrition_event")


class ChurnPrediction(Base):
    """Almacena predicciones de riesgo de rotación y principales drivers SHAP."""

    __tablename__ = "churn_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    legajo: Mapped[str] = mapped_column(
        String(20), ForeignKey("employees.legajo", ondelete="CASCADE"), index=True
    )
    model_version: Mapped[str] = mapped_column(String(50), nullable=False)
    churn_probability: Mapped[float] = mapped_column(Float, nullable=False)
    risk_tier: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    top_driver_1: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    top_driver_2: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    top_driver_3: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    scored_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )

    employee: Mapped["Employee"] = relationship(back_populates="predictions")


def create_db_engine(database_url: str | None = None) -> Engine:
    """Crea un Engine SQLAlchemy configurado para SQLite o PostgreSQL."""
    url = database_url or get_settings().database_url
    connect_args: dict[str, object] = {}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(url, echo=False, future=True, connect_args=connect_args)


def get_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Devuelve una fábrica de sesiones ORM."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Crea todas las tablas definidas en el metadata si no existen."""
    Base.metadata.create_all(bind=engine)

