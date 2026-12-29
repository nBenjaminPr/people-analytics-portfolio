# People Analytics & HR Tech — Retención de Talento IT Remoto

Proyecto integral (**end-to-end**) de **People Analytics y Data Engineering** diseñado para demostrar capacidades de ingeniería de datos, modelado estadístico de supervivencia, Machine Learning explicable y visualización ejecutiva orientadas a empresas IT que contratan talento en modalidad remota.

> **Privacidad y datos:** el 100% de la nómina es **sintética y anonimizada**, generada de forma reproducible mediante `Faker` y reglas estadísticas (`seed=42`). No contiene información de personas ni organizaciones reales.

> **Visualizacion:** Los datos compartidos tambien pueden ser visto en Google Sheets y presentados en Data Studio 
Archivo de Sheets: https://docs.google.com/spreadsheets/d/1qiJMY56NY2-XUcTP59e0is5o0RMso55w-AwfubxDB5g/edit?usp=sharing
> Archivo de Data S: https://datastudio.google.com/reporting/8162baad-c4fc-4447-b362-8183aeee8e14


---

## 🎯 Problema de Negocio que Resuelve

En organizaciones tecnológicas remotas, la rotación voluntaria en perfiles críticos (*Ingeniería de Software*, *Data & Analytics*, *Cloud*) impacta directamente los tiempos de entrega y el costo de reemplazo. Este proyecto responde a tres preguntas clave de negocio:

1. **¿Cómo está compuesta nuestra dotación y equidad salarial interna?** (Headcount, demografía, modalidades y *compa-ratio*).
2. **¿Cuándo y por qué perdemos talento?** (Series mensuales, motivos voluntarios/involuntarios, curvas **Kaplan-Meier**, test **Log-Rank** y **Cox Proportional Hazards**).
3. **¿Qué colaboradores activos tienen mayor riesgo de fuga y qué factores lo explican?** (Scoring predictivo con `scikit-learn` y explicabilidad global/local con **SHAP** persistida en SQL).

---

## 🛠️ Stack Tecnológico

- **Lenguaje y Datos:** Python 3.11+ (validado en Python 3.13), `pandas`, `numpy`, `Faker`
- **Base de Datos y ORM:** `SQLAlchemy` 2.0, `SQLite` (migrable a `PostgreSQL` mediante `DATABASE_URL`)
- **Analítica Avanzada y ML:** `lifelines` (Kaplan-Meier, Log-Rank, Cox PH), `scikit-learn` (Random Forest + ColumnTransformer), `shap` (`TreeExplainer`)
- **Visualización:** `Streamlit` (app multipágina) + `Plotly` + Jupyter Notebooks
- **Calidad y Testing:** `pytest` (27 pruebas unitarias, de integración y smoke-tests `AppTest` de Streamlit), código tipado, docstrings y logging estructurado

---

## 📊 Resultados Observados sobre el Dataset Sintético (850 colaboradores)

Ejecutando `python -m src.pipeline` con la configuración por defecto (`seed=42`, fecha de corte `2026-12-01`):

- **Nómina procesada:** 850 registros (**719 activos**, **131 bajas** → rotación global **15.41%**).
- **Supervivencia (`lifelines`):**
  - Retención estimada Kaplan-Meier a 12 meses: **93.75%**.
  - Contraste Log-Rank por `modalidad`: estadístico **31.9246** (`p < 0.001`), confirmando diferencias significativas entre *Remoto*, *Híbrido* y *Presencial*.
  - Regresión **Cox PH** (`C-index = 0.7276`): `modalidad_presencial` presenta un *Hazard Ratio* de **2.0036** (`p = 0.00338`) frente a remoto, mientras que mayor `satisfaccion_enps` reduce el riesgo (`HR = 0.8450`, `p = 0.00008`).
- **Modelo Predictivo + SHAP (`rf-shap-v1.0`):**
  - **ROC-AUC (hold-out):** `0.8212` | **CV ROC-AUC (5-fold):** `0.8198` | **PR-AUC:** `0.5725`.
  - **Scoring sobre 719 activos** persistido en `churn_predictions`: **28 Riesgo Alto**, **269 Medio**, **422 Bajo**, cada uno con sus **top 3 drivers SHAP**.

---

## 📁 Estructura del Proyecto

```text
people-analytics-portfolio/
├── app/                              # Dashboard multipágina en Streamlit + Plotly
│   ├── main.py                       # Portada ejecutiva y navegación
│   ├── components/                   # Carga cacheada desde SQL, KPI cards y gráficos Plotly
│   └── pages/
│       ├── 01_overview_dotacion.py   # Dotación, demografía, modalidades y bandas salariales
│       ├── 02_rotacion_supervivencia.py # Rotación, motivos, Kaplan-Meier y Cox PH
│       └── 03_riesgo_fuga_shap.py    # Scoring individual, SHAP global/local y descarga CSV
├── data/
│   ├── raw/                          # CSV sintético crudo
│   ├── processed/                    # CSV limpio y con features derivadas
│   └── database/                     # Base SQLite (people_analytics.db)
├── docs/                             # Documentación técnica y de negocio
│   ├── architecture.md               # Arquitectura, flujo ETL-ML y guía PostgreSQL
│   ├── data_dictionary.md            # Esquema completo de columnas y tablas SQL
│   └── kpi_definitions.md            # Fórmulas de KPIs, supervivencia y métricas ML
├── notebooks/                        # Notebooks reproducibles de EDA y modelado
│   ├── 01_eda_dotacion_rotacion.ipynb
│   └── 02_survival_y_churn_modeling.ipynb
├── src/                              # Código fuente modular y tipado
│   ├── config.py                     # Configuración centralizada y soporte .env
│   ├── logger.py                     # Logging a consola y archivo
│   ├── pipeline.py                   # Orquestador CLI end-to-end
│   ├── data_generation/synthetic_hr.py
│   ├── etl/                          # cleaning.py, features.py, loader.py
│   ├── database/                     # models.py (SQLAlchemy ORM), queries.py (SQL)
│   └── analytics/                    # kpis.py, survival.py, churn_model.py
├── tests/                            # Suite pytest (ETL, DB/SQL, Supervivencia, ML/SHAP, App)
├── pyproject.toml
└── requirements.txt
```

---

## 🚀 Cómo Ejecutarlo Localmente

### 1. Clonar e instalar dependencias

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
*(Si PowerShell bloquea `Activate.ps1` o preferís ejecutar sin activar el entorno, usá siempre los binarios de `.venv`: `.\.venv\Scripts\python.exe -m ...` para evitar que Windows tome el Python global del sistema).*

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Ejecutar el pipeline completo (Generación / ETL / SQLite / ML + SHAP)

```powershell
.\.venv\Scripts\python.exe -m src.pipeline
```
*(Usá `--regenerate` si querés regenerar el CSV crudo desde cero).*

### 3. Correr la suite completa de tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

### 4. Abrir el dashboard interactivo en Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

---

## 📚 Documentación Complementaria

- [Arquitectura Técnica y Migración a PostgreSQL](docs/architecture.md)
- [Diccionario de Datos](docs/data_dictionary.md)
- [Definiciones de KPIs y Modelos Estadísticos](docs/kpi_definitions.md)

