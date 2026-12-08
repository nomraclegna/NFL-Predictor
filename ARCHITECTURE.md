# Arquitectura del Sistema: NFL Game Predictor

## 1. Visión General y Enfoque Híbrido

**NFL Game Predictor** es un pipeline de Machine Learning *pre-game* (previo al inicio de cada partido) diseñado para predecir tanto el **diferencial de puntos esperado** (`point_diff = home_score - away_score`) como la **probabilidad calibrada de victoria local** (`home_win`) en partidos de temporada regular y playoffs de la NFL.

En lugar de entrenar un clasificador binario directo (que descarta la magnitud de la victoria), el sistema implementa una **arquitectura híbrida en dos etapas**:

1. **Motor Principal (Regresión Continua Robusta):** Modela el margen esperado $\mu = \widehat{\text{point\_diff}}$ recortando palizas atípicas en el entrenamiento (`clipping` en $\pm 28.0$ puntos) y utilizando funciones de pérdida resistentes a *outliers* (*Pseudo-Huber* / *Huber* en árboles y regularización L2 con `RidgeCV`).
2. **Calibración Probabilística:** Transforma el margen proyectado $\mu$ en una probabilidad calibrada $P(\text{home\_win} = 1)$ comparando dos enfoques:
   - **Distribución Normal Acumulada (CDF):** $P(\text{home\_win}) = \Phi(\mu / \sigma)$, optimizando $\sigma$ dinámicamente sobre predicciones *out-of-sample* previas para minimizar el *Log-Loss*.
   - **Platt Scaling:** Regresión logística ajustada sobre los márgenes predichos *out-of-sample*.

---

## 2. Flujo de Datos y Estructura del Proyecto

```
nfl-predictor/
├── .streamlit/
│   └── config.toml            # Tema oscuro y toolbar minimalista
├── src/
│   ├── nfl_predictor/
│   │   └── __init__.py        # Punto de entrada del script CLI
│   ├── ui/
│   │   ├── styles.py          # Tokens CSS, controles BaseWeb y tema Plotly
│   │   └── components.py      # Componentes HTML (hero, tarjetas, podio)
│   ├── build_dataset.py       # Descarga, Elo dinámico, EWM pre-game y exportación a Parquet
│   ├── train.py               # Walk-forward validation, calibración OOS y benchmark vs Vegas
│   └── predict.py             # CLI de inferencia para la próxima jornada programada
├── app.py                     # Interfaz web interactiva con Streamlit y Plotly
├── data/
│   └── nfl_features.parquet
├── models/
│   └── nfl_hybrid_model.joblib
├── ARCHITECTURE.md
├── README.md
└── pyproject.toml
```

```mermaid
flowchart LR
    A["nflreadpy (2017-2026)"] --> B["src/build_dataset.py"]
    B -->|"Elo + EWM shift(1) + Matchups"| C["data/nfl_features.parquet"]
    C --> D["src/train.py"]
    D -->|"Walk-Forward + Calibracion OOS"| E["models/nfl_hybrid_model.joblib"]
    A -->|"Calendario pendiente + PBP reciente"| F["src/predict.py"]
    E --> F
    F --> G["Tabla CLI de Predicciones"]
    C --> H["app.py (Streamlit + Plotly)"]
    E --> H
    A --> H
```

---

## 3. Ingeniería de Variables (*Feature Engineering*)

El dataset final ([data/nfl_features.parquet](data/nfl_features.parquet)) contiene **2,656 partidos** (temporadas 2017–2026), **32 franquicias normalizadas** y **31 variables predictoras** sin valores nulos (`0` NaNs).

### 3.1 Normalización de Franquicias
En `nflverse`, los calendarios históricos (`load_schedules`) conservan códigos antiguos como `OAK` (2017–2019), mientras que las jugadas (`load_pbp`) ya usan `LV`. `normalize_team_abbr` unifica ambos orígenes mediante `TEAM_ABBR_MAP` (`OAK -> LV`, `SD -> LAC`, `STL/LAR -> LA`, `WSH -> WAS`), evitando pérdida de partidos y manteniendo continuidad histórica en Elo y medias móviles.

### 3.2 Sistema Elo Dinámico (`compute_elo_ratings`)
Captura la fuerza base acumulada de cada equipo desde el inicio de la serie histórica:
- **Inicialización:** `ELO_INIT = 1500.0`.
- **Regresión entre temporadas:** Al cambiar de temporada se aplica una regresión a la media del **33%** (`ELO_REGRESSION = 0.33`) hacia `1500.0` (`regress_elo_to_mean`), estabilizando las primeras semanas donde las estadísticas recientes aún tienen poca muestra.
- **Ventaja de localía:** `+48.0` puntos Elo para el local (`ELO_HFA = 48.0`), o `0.0` si `location == "Neutral"`.
- **Actualización post-partido:** Usa `ELO_K = 20.0` con multiplicador logarítmico por margen de victoria (*MOV multiplier*) ajustado por la sorpresa esperada.
- **Variables generadas:** `home_elo_pre`, `away_elo_pre` y `elo_diff`.

### 3.3 Eficiencia por Jugada y Tendencia Reciente (`span=5`)
A partir de jugadas reales de pase y carrera (`play_type` en `["pass", "run"]` con `epa` válido), se calculan por equipo y partido 9 métricas base (`TEAM_METRICS`):
- **EPA Ofensivo / Defensivo:** `off_epa_pass`, `off_epa_rush`, `def_epa_pass_allowed`, `def_epa_rush_allowed`.
- **Success Rate:** `off_success_rate` y `def_success_rate_allowed` (consistencia jugada a jugada).
- **Tasa de Pérdidas de Balón (Turnovers):** `off_turnover_rate` y `def_turnover_rate_forced` (intercepciones + balones sueltos perdidos).
- **Diferencial de puntos por equipo:** `team_point_diff`.

Sobre estas métricas se aplica un promedio móvil exponencial `.ewm(span=5, min_periods=1).mean()` precedido por `.shift(1)` para ambos equipos (`home_*` y `away_*`).

### 3.4 Enfrentamientos Directos (*Matchups*) y Contexto
- **Matchups de Pase y Carrera (por suma algebraica):** En EPA defensivo permitido, un valor **negativo** indica una defensa élite y uno **positivo** indica una defensa permisiva. Por ello, la ventaja esperada de una ofensiva frente a la defensa rival se obtiene **sumando** ambos términos:
  - `matchup_pass_home = home_off_epa_pass + away_def_epa_pass_allowed`
  - `matchup_pass_away = away_off_epa_pass + home_def_epa_pass_allowed`
  - `matchup_rush_home = home_off_epa_rush + away_def_epa_rush_allowed`
  - `matchup_rush_away = away_off_epa_rush + home_def_epa_rush_allowed`
- **Diferenciales netos:** `net_success_rate`, `net_turnover_rate` y `net_ewm_point_diff`.
- **Contexto situacional:** `rest_diff` (`home_rest - away_rest`), `is_neutral_site` e `is_playoff`.

**Verificación de señal (`point_diff`):** `elo_diff` (`r = 0.382`), `matchup_pass_home` (`r = 0.195`), frente al benchmark de mercado `spread_line` (`r = 0.449`).

---

## 4. Prevención Estricta de *Data Leakage*

1. **Orden cronológico determinista:** Todos los cálculos secuenciales se ordenan por `["season", "week", "gameday", "gametime_sort", "game_id"]`.
2. **Elo estrictamente *pre-game*:** El rating de cada equipo se registra **antes** de procesar el marcador final y actualizar los ratings del partido.
3. **Desplazamiento temporal `.shift(1)`:** En `add_ewm_features`, toda ventana móvil exponencial se calcula sobre `s.shift(1)` agrupado por equipo; así, la semana $N$ solo observa estadísticas hasta la semana $N-1$.
4. **Cero *train/serve skew*:** `src/predict.py` importa directamente `compute_elo_ratings`, `compute_team_game_stats`, `compute_latest_team_ewm` y `build_matchup_features` desde `src/build_dataset.py`, garantizando transformaciones idénticas entre entrenamiento e inferencia.
5. **Validación temporal *Walk-Forward*:** Prohibido el muestreo aleatorio. Para cada `(season, week)` evaluado, los regresores se entrenan únicamente con partidos estrictamente anteriores (`season < s` o `(season == s) & (week < w)`).
6. **Calibración *Out-of-Sample* (OOS):** Se generan predicciones *walk-forward* desde 2022 (`CALIB_START_SEASON = 2022`) para disponer de historial OOS limpio antes de evaluar el periodo oficial **2024–2026**. En cada semana evaluada, tanto $\sigma$ como `LogisticRegression` (Platt) se ajustan solo con predicciones OOS pasadas.
7. **Clipping exclusivo de entrenamiento:** El recorte de palizas a $\pm 28.0$ puntos se aplica únicamente a `y_train`; la evaluación del **MAE** se realiza contra el `point_diff` real sin recortar.

---

## 5. Resultados de Validación Temporal (2024–2026)

Evaluación oficial semana a semana sobre **749 partidos** (temporadas 2024–2026), comparando 4 arquitecturas frente a la línea histórica de apuestas (`spread_line` de Vegas calibrada con el mismo esquema OOS):

| Modelo | MAE (pts) | Accuracy | Brier (Norm) | Log-Loss (Norm) | Brier (Platt) | Log-Loss (Platt) | $\sigma$ Prom. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ridge \*** (`RidgeCV`) | **9.904** | 65.82% | **0.2130** | **0.6139** | 0.2138 | 0.6155 | 11.31 |
| **HybridBlend** (`50/25/25`) | 9.912 | **65.95%** | 0.2135 | 0.6149 | 0.2145 | 0.6171 | 12.41 |
| **XGBoost** (`Pseudo-Huber`) | 9.953 | 65.69% | 0.2156 | 0.6198 | 0.2169 | 0.6225 | 14.96 |
| **LightGBM** (`Huber`) | 9.980 | 65.55% | 0.2160 | 0.6206 | 0.2171 | 0.6230 | 13.76 |
| *Vegas (`spread_line`)* | *9.597* | *68.22%* | *0.2071* | *0.6002* | *0.2072* | *0.6007* | *10.49* |

### Análisis de la Selección del Modelo Ganador
- **Ganador:** `Ridge` (`StandardScaler + RidgeCV`) con calibración `normal_cdf` (parámetro final $\sigma = 10.85$ ajustado sobre todo el historial OOS 2022–2026).
- **Por qué supera a los árboles:** En datos agregados a nivel equipo-partido (~2,600 observaciones y alta varianza estocástica propia de la NFL), las relaciones principales entre diferencial Elo, matchups EPA y contexto son altamente aditivas y lineales. La regularización L2 de `RidgeCV` controla el sobreajuste mejor que los modelos basados en árboles, logrando el menor **MAE (`9.904` pts)**, **Brier Score (`0.2130`)** y **Log-Loss (`0.6139`)**, quedando a apenas ~0.31 puntos de MAE y ~0.0137 de Log-Loss respecto a las líneas de cierre de Vegas (que incorporan reportes de lesiones y dinero de mercado).
- **Por qué vence `normal_cdf` sobre `Platt Scaling`:** La distribución de márgenes en la NFL es aproximadamente simétrica y centrada cerca de los márgenes proyectados; fijar un único grado de libertad ($\sigma$) reduce la varianza de estimación frente a ajustar pendiente + intercepto de regresión logística.

---

## 6. Interfaz Web Interactiva (`app.py`)

El dashboard construido con **Streamlit** y **Plotly** se conecta directamente con [src/build_dataset.py](src/build_dataset.py), [src/train.py](src/train.py) y [models/nfl_hybrid_model.joblib](models/nfl_hybrid_model.joblib) para reutilizar exactamente la misma ingeniería de variables y calibración probabilística:

- **Estrategia de Caché:** Usa `@st.cache_resource` (`load_artifact`) para mantener cargado el modelo en memoria y `@st.cache_data` (`load_historical_df`, `load_teams_df`, `load_live_state`, `load_oos_calibration_data`) para evitar recálculos al cambiar de pestaña o simular escenarios.
- **4 Vistas Principales:**
  1. **Predicciones de la jornada:** partido destacado (*Hero*), tarjetas planas agrupadas por día con comparativa `Modelo vs. Vegas`, detección de oportunidades de valor frente a `spread_line` y desplegable estadístico por encuentro.
  2. **Simulador:** permite cruzar cualquiera de los 32 equipos ajustando sede neutral, postemporada y días de descanso, mostrando margen y probabilidad junto con un gráfico radar percentil y barras de EPA por jugada.
  3. **Clasificación Elo:** podio de líderes, ranking completo de las 32 franquicias con métricas EWM y gráfica interactiva de evolución semanal del Elo por temporada.
  4. **Rendimiento y calibración:** métricas *walk-forward* 2024–2026 frente a Vegas, diagrama de fiabilidad por deciles fuera de muestra y gráfica de pesos estandarizados del modelo `Ridge`.

---

## 7. Comandos de Ejecución

```bash
# 1. Construir el dataset histórico con Elo, EWM(span=5) y matchups
uv run src/build_dataset.py

# 2. Ejecutar validación temporal walk-forward y guardar models/nfl_hybrid_model.joblib
uv run src/train.py

# 3. Predecir la próxima jornada pendiente en consola (ej. 2026 Semana 13)
uv run src/predict.py

# Opcional: especificar temporada y semana manualmente
uv run src/predict.py --season 2026 --week 13

# 4. Levantar el dashboard web interactivo en http://localhost:8501
uv run streamlit run app.py
```
