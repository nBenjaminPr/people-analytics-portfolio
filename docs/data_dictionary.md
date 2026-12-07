# Diccionario de Datos

Todos los registros del proyecto son **100% sintéticos y anonimizados**, generados mediante `src/data_generation/synthetic_hr.py`.

---

## 1. Columnas Base de RRHH

| Columna (CSV / Negocio) | Columna SQL (`employees`) | Tipo | Descripción y Reglas de Negocio |
| :--- | :--- | :--- | :--- |
| `Legajo` | `legajo` | `str` (PK) | Identificador único del colaborador (`LEG-1001`..`LEG-1850`). |
| `Nombre` | `nombre` | `str` | Nombre completo ficticio generado con `Faker` (`es_AR`, `es_MX`, `es_ES`). |
| `Área` | `area` | `str` | Área organizacional (`Ingeniería de Software`, `Data & Analytics`, `Producto & Diseño`, `Infraestructura & Cloud`, `QA & Automation`, `People & Cultura`, `Comercial & Customer Success`). |
| `Fecha_ingreso` | `fecha_ingreso` | `date` | Fecha de alta contractual en la compañía. |
| `Puesto` | `puesto` | `str` | Rol asignado, coherente con `Área` y `Seniority`. |
| `Estado` | `estado` | `str` | Situación laboral actual: `Activo` o `Baja`. |
| `Fecha_nac` *(alias: `Fecha de nac.`)* | `fecha_nac` | `date` | Fecha de nacimiento (edad mínima al ingreso ≥ 19 años). |
| `Edad` | `edad` | `int` | Años cumplidos a la fecha de corte (`Activo`) o a la `Fecha_baja` (`Baja`). Recalculada en ETL. |
| `Rango` | `rango` | `str` | Rango etario estándar: `18-24`, `25-34`, `35-44`, `45-54`, `55+`. |
| `Nivel_educativo` *(alias: `Nivel educativo`)* | `nivel_educativo` | `str` | Máximo nivel alcanzado (`Secundario completo` a `Posgrado / Maestría`). |
| `Fecha_baja` | `fecha_baja` | `date \| null` | Fecha de egreso. Nula para `Activo`; obligatoria y `> Fecha_ingreso` para `Baja`. |
| `Motivo` | `motivo` | `str \| null` | Razón de salida (nula para `Activo`). |
| `Género` | `genero` | `str` | Identidad declarada (`Femenino`, `Masculino`, `No binario`, `Prefiere no responder`). |

---

## 2. Variables Complementarias de Contexto IT Remoto

| Columna | Columna SQL | Tipo | Descripción |
| :--- | :--- | :--- | :--- |
| `Seniority` | `seniority` | `str` | Nivel de carrera: `Trainee/Junior`, `Semi-Senior`, `Senior`, `Lead/Staff`. |
| `Modalidad` | `modalidad` | `str` | Esquema de trabajo: `Remoto`, `Híbrido` o `Presencial`. |
| `Pais` | `pais` | `str` | País de residencia (`Argentina`, `Colombia`, `México`, `Uruguay`, `Chile`, `España`). |
| `Salario_mensual_USD` | `salario_mensual_usd` | `int` | Compensación bruta mensual en dólares estadounidenses. |
| `Meses_desde_ultimo_aumento` | `meses_desde_ultimo_aumento` | `int` | Meses transcurridos desde la última revisión salarial. |
| `Performance_score` | `performance_score` | `float` | Calificación de desempeño en escala `1.50` a `5.00`. |
| `Satisfaccion_eNPS` | `satisfaccion_enps` | `int` | Índice de satisfacción interna en escala `1` a `10`. |
| `Manager_id` | `manager_id` | `str \| null` | `Legajo` del líder directo dentro del área (nulo para referentes tope). |

---

## 3. Atributos Derivados por el Pipeline ETL (`src/etl/features.py`)

| Columna | Columna SQL | Tipo | Fórmula / Lógica |
| :--- | :--- | :--- | :--- |
| `Antiguedad_dias` | `antiguedad_dias` | `int` | Días entre `Fecha_ingreso` y `Fecha_baja` (si `Baja`) o fecha de corte (`Activo`). |
| `Antiguedad_meses` | `antiguedad_meses` | `float` | `round(Antiguedad_dias / 30.4375, 2)`. |
| `Rango_antiguedad` | `rango_antiguedad` | `str` | Bandas: `< 6m`, `6-12m`, `1-2 años`, `2-4 años`, `4+ años`. |
| `Compa_ratio` | `compa_ratio` | `float` | `Salario_mensual_USD / Mediana_Salarial(Área, Seniority)`. |
| `Es_baja` | `es_baja` | `int` | Indicador binario de evento (`1` = `Baja`, `0` = `Activo`). |
| `Categoria_motivo` | `categoria_motivo` | `str \| null` | `Involuntaria` (`Desvinculación por desempeño`, `Reestructuración`), `Voluntaria` (resto de bajas), `null` (`Activo`). |
| `Cohorte_ingreso` | `cohorte_ingreso` | `str` | Trimestre de ingreso en formato `YYYY-Q[1-4]`. |

---

## 4. Tablas Adicionales en Base de Datos

- **`attrition_events`**: registro normalizado de cada egreso (`id`, `legajo` FK único, `fecha_baja`, `anio_baja`, `mes_baja`, `motivo`, `categoria_motivo`, `antiguedad_meses_al_egreso`, `area`, `seniority`).
- **`churn_predictions`**: scoring persistido para colaboradores activos (`id`, `legajo` FK, `model_version`, `churn_probability`, `risk_tier`, `top_driver_1`, `top_driver_2`, `top_driver_3`, `scored_at`).

