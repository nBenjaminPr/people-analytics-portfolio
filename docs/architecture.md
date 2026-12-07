# Arquitectura Técnica — People Analytics & HR Tech

Este documento describe la arquitectura modular del proyecto, diseñada con separación clara de responsabilidades entre generación de datos sintéticos, ingeniería de datos (ETL), persistencia relacional, analítica avanzada (supervivencia + ML explicable) y capa de consumo visual.

---

## 1. Flujo de Datos End-to-End

```mermaid
flowchart LR
    A["Generador Sintético<br/>(Faker + NumPy)"] --> B["data/raw/employees_synthetic_raw.csv"]
    B --> C["ETL: cleaning.py<br/>Validación, fechas, deduplicación"]
    C --> D["ETL: features.py<br/>Antigüedad, Compa-ratio, Cohortes"]
    D --> E["data/processed/employees_processed.csv"]
    D --> F["ETL: loader.py<br/>Carga transaccional SQLAlchemy"]
    F --> G[("SQLite / PostgreSQL<br/>employees | attrition_events | churn_predictions")]
    G --> H["Analítica & ML<br/>kpis.py | survival.py | churn_model.py"]
    H --> G
    G --> I["App Streamlit + Plotly<br/>(3 vistas ejecutivas)"]
    H --> I
    G --> J["Notebooks EDA & ML"]
```

---

## 2. Capas del Sistema

| Capa | Módulos | Responsabilidad |
| :--- | :--- | :--- |
| **Configuración & Logging** | `src/config.py`, `src/logger.py` | Parámetros inmutables (`Settings`), rutas centralizadas, soporte `.env` y logging estructurado a consola + archivo. |
| **Generación Sintética** | `src/data_generation/synthetic_hr.py` | Simula una nómina IT remota anonimizada con patrones causales realistas de rotación (atraso salarial, eNPS, modalidad, compa-ratio). |
| **ETL & Calidad** | `src/etl/cleaning.py`, `features.py`, `loader.py` | Soporta CSV con `,` o `;` (Excel LatAm), parsea formatos ISO y `dd/mm/yy`, valida invariantes `Activo`/`Baja`, recalcula `Edad` y `Rango`, construye features y carga idempotentemente en DB. |
| **Base de Datos (ORM + SQL)** | `src/database/models.py`, `queries.py` | Modelos SQLAlchemy 2.0 (`Employee`, `AttritionEvent`, `ChurnPrediction`) y consultas SQL agregadas reutilizables. |
| **Analítica & ML** | `src/analytics/kpis.py`, `survival.py`, `churn_model.py` | KPIs ejecutivos, series mensuales, curvas Kaplan-Meier, Log-Rank, regresión Cox PH (`lifelines`) y Random Forest balanceado + `SHAP` (`TreeExplainer`). |
| **Orquestación** | `src/pipeline.py` | Ejecuta el flujo completo desde CLI (`python -m src.pipeline`). |
| **Presentación** | `app/main.py`, `app/pages/`, `app/components/` | Dashboard multipágina en Streamlit con gráficos Plotly cacheados desde SQLite y exportación accionable. |

---

## 3. Migración de SQLite a PostgreSQL

Por defecto, `Settings.database_url` utiliza SQLite local (`sqlite:///data/database/people_analytics.db`). Para migrar a PostgreSQL en producción o staging:

1. Instalar el driver correspondiente (ej. `psycopg[binary]` o `psycopg2-binary`).
2. Definir la variable de entorno `DATABASE_URL` (o crear un archivo `.env` en la raíz):
   ```env
   DATABASE_URL=postgresql+psycopg://usuario:password@host:5432/people_analytics
   ```
3. Ejecutar el pipeline:
   ```powershell
   python -m src.pipeline
   ```

SQLAlchemy creará automáticamente las tablas `employees`, `attrition_events` y `churn_predictions` en PostgreSQL sin modificar el código de negocio ni las consultas en `src/database/queries.py`.

---

## 4. Decisiones Clave de Ingeniería

- **Zero Data Leakage:** el modelo predictivo excluye explícitamente `estado`, `es_baja`, `fecha_baja`, `motivo` y `categoria_motivo` de las variables de entrada.
- **Idempotencia:** tanto `load_to_database` como `save_predictions_to_db` operan dentro de transacciones atómicas, permitiendo re-ejecutar el pipeline sin duplicar registros.
- **Resiliencia a exportaciones reales de RRHH:** `cleaning.py` contempla alias de columnas (`Fecha de nac.` → `Fecha_nac`, `Nivel educativo` → `Nivel_educativo`), separador `;` de Excel en español y fechas de 2 dígitos con ajuste de siglo para nacimientos.

