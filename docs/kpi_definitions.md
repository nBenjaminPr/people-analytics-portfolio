# Definiciones de KPIs y Modelos Analíticos

Este documento detalla las fórmulas matemáticas y criterios estadísticos utilizados en `src/analytics/` y el dashboard Streamlit.

---

## 1. KPIs Descriptivos de People Analytics (`src/analytics/kpis.py`)

- **Headcount Activo:** cantidad de colaboradores con `Estado = 'Activo'` a la fecha de corte.
- **Tasa de Rotación Global (%):**
  $$\text{Rotación Global} = \frac{\text{Total Bajas}}{\text{Total Histórico (Activos + Bajas)}} \times 100$$
- **Tasa de Rotación Voluntaria (%):**
  $$\text{Rotación Voluntaria} = \frac{\text{Bajas Voluntarias}}{\text{Total Histórico}} \times 100$$
- **Tasa de Retención Global (%):** $100 - \text{Rotación Global}$.
- **Tasa de Rotación Mensual (%):** para cada mes $t$:
  $$\text{Rotación Mensual}_t = \frac{\text{Bajas}_t}{\text{Headcount Cierre}_t + 0.5 \times \text{Bajas}_t} \times 100$$
- **Compa-Ratio Salarial:**
  $$\text{Compa-Ratio}_i = \frac{\text{Salario Mensual USD}_i}{\text{Mediana Salarial}(\text{Área}_i, \text{Seniority}_i)}$$
  Valores $< 1.00$ indican remuneración por debajo de la mediana interna del segmento.

---

## 2. Análisis de Supervivencia (`src/analytics/survival.py`)

Utiliza datos censurados por derecha (*right-censored*), donde:
- **Tiempo al evento ($T$):** `Antiguedad_meses`.
- **Indicador de evento ($E$):** `Es_baja` (`1` = evento observado, `0` = colaborador activo censurado a la fecha de corte).

Métodos aplicados con `lifelines`:
1. **Estimador Kaplan-Meier:** estima la función de supervivencia $S(t) = P(T > t)$ e intervalos de confianza del 95%, además de hitos puntuales de retención a 6, 12, 24 y 36 meses.
2. **Test Log-Rank Multivariado:** evalúa la hipótesis nula de igualdad entre curvas de retención por segmento ($p < 0.05$ indica diferencia estadísticamente significativa).
3. **Regresión de Riesgos Proporcionales de Cox (Cox PH):** estima el *Hazard Ratio* ($\text{HR} = e^{\beta}$) de cada covariable manteniendo constantes las demás:
   - $\text{HR} > 1$: incrementa el riesgo instantáneo de salida.
   - $\text{HR} < 1$: actúa como factor protector de retención.
   - Evaluado mediante el **Índice de Concordancia (C-index)**.

---

## 3. Modelo Predictivo y Explicabilidad SHAP (`src/analytics/churn_model.py`)

- **Algoritmo:** `RandomForestClassifier` balanceado (`class_weight="balanced"`) dentro de un `Pipeline` de `scikit-learn` con `ColumnTransformer` (`SimpleImputer` + `OneHotEncoder`).
- **Validación:** división estratificada 75/25 (*hold-out*) y validación cruzada estratificada de 5 pliegues (`StratifiedKFold`), reportando **ROC-AUC**, **PR-AUC**, **F1**, **Precision** y **Recall**.
- **Segmentación de Riesgo (`risk_tier`):**
  - `Alto`: probabilidad $\ge 0.60$
  - `Medio`: probabilidad $\in [0.35, 0.60)$
  - `Bajo`: probabilidad $< 0.35$
- **Explicabilidad SHAP (`shap.TreeExplainer`):**
  - **Global:** promedio de $|\text{SHAP}|$ por variable sobre el conjunto de test.
  - **Local:** contribución exacta de cada variable para un colaborador activo específico, extrayendo los **top 3 drivers** (`+riesgo` / `-riesgo`) persistidos en `churn_predictions`.

