# NFL Predictor

Pipeline híbrido de Machine Learning pre-partido y aplicación web en **Streamlit** para proyectar diferenciales de puntos, probabilidades calibradas de victoria y oportunidades de valor frente a las líneas de Las Vegas en la NFL (temporada regular y postemporada).

## Funcionalidades principales

- **Predicciones de la jornada:** partido destacado, métricas resumen de la semana, cartelera agrupada por día con tarjetas de partido, comparativa directa `Modelo vs. Vegas`, badge para oportunidades de valor con umbral configurable y desplegable estadístico por encuentro (Elo, descanso, EPA ofensivo/defensivo, tasa de éxito y cruces directos).
- **Simulador:** enfrentamientos hipotéticos entre cualquiera de las 32 franquicias ajustando sede neutral, postemporada y días de descanso, con gráfico radar percentil en la NFL y barras comparativas de EPA por jugada.
- **Clasificación Elo:** podio de los 3 líderes de la liga, tabla completa de los 32 equipos con métricas móviles exponenciales (EWM, ventana 5) y gráfica interactiva de evolución semanal de Elo.
- **Rendimiento y calibración:** evaluación temporal estricta fuera de muestra (2024–2026) frente a la línea de Vegas, diagrama de fiabilidad por deciles y pesos estandarizados del modelo.
- **CLI de consola (`src/predict.py`):** tabla rápida en terminal con las proyecciones de la próxima jornada pendiente o de una temporada y semana específica.

## Resumen de rendimiento (validación temporal 2024–2026)

Evaluación semana por semana (*walk-forward*, sin *data leakage*) sobre **749 partidos**:

| Modelo | MAE (pts) | Precisión | Brier (Normal) | Log-Loss (Normal) |
| :--- | :---: | :---: | :---: | :---: |
| **Ridge (`RidgeCV`)** *(ganador)* | **9.904** | 65.82% | **0.2130** | **0.6139** |
| **HybridBlend** (`50/25/25`) | 9.912 | **65.95%** | 0.2135 | 0.6149 |
| **XGBoost** (`Pseudo-Huber`) | 9.953 | 65.69% | 0.2156 | 0.6198 |
| **LightGBM** (`Huber`) | 9.980 | 65.55% | 0.2160 | 0.6206 |
| *Vegas (`spread_line`)* | *9.597* | *68.22%* | *0.2071* | *0.6002* |

Consulta [ARCHITECTURE.md](ARCHITECTURE.md) para el detalle completo sobre ingeniería de variables, prevención de *data leakage*, calibración probabilística y criterios de selección del modelo.

## Estructura del proyecto

```text
nfl-predictor/
├── .streamlit/
│   └── config.toml            # Tema oscuro base y toolbar minimalista
├── data/
│   └── nfl_features.parquet   # Dataset pre-partido (2017–2026, 31 variables)
├── models/
│   └── nfl_hybrid_model.joblib # Artefacto entrenado y calibrador
├── src/
│   ├── nfl_predictor/
│   │   └── __init__.py        # Punto de entrada CLI (nfl-predictor)
│   ├── ui/
│   │   ├── styles.py          # Tokens CSS, controles BaseWeb y tema Plotly
│   │   └── components.py      # Cabecera, hero, tarjetas y componentes HTML
│   ├── build_dataset.py       # Descarga (nflreadpy), Elo dinámico y EWM
│   ├── train.py               # Validación walk-forward y calibración OOS
│   └── predict.py             # Inferencia pre-partido en consola
├── app.py                     # Aplicación web Streamlit
├── ARCHITECTURE.md            # Documentación técnica y métricas
├── pyproject.toml             # Metadatos y dependencias
└── README.md
```

## Instalación y uso

### Requisitos

- Python `>= 3.14`
- [`uv`](https://docs.astral.sh/uv/)

### 1. Instalar dependencias

```bash
uv sync
```

### 2. Iniciar la aplicación web

```bash
uv run streamlit run app.py
```

### 3. Consultar predicciones en consola (CLI)

```bash
# Próxima jornada pendiente
uv run src/predict.py

# O usando el script instalado del paquete
uv run nfl-predictor

# Temporada y semana específicas
uv run src/predict.py --season 2026 --week 14
```

### 4. Actualización de datos y reentrenamiento

- **Jornadas nuevas en vivo:** al iniciar `app.py` (o `src/predict.py`), los calendarios recientes, marcadores, líneas de Vegas, Elo actual y EWM reciente se actualizan automáticamente desde `nflreadpy` (con caché de 1 hora en memoria de Streamlit y 24 horas en disco dentro de `.cache/nflreadpy`). Desde el botón **Modelo y datos** en la app puedes recargar los datos o limpiar la caché manualmente.
- **Reentrenar el modelo histórico:** cuando quieras incorporar los resultados más recientes al dataset de entrenamiento y recalcular los pesos en `models/nfl_hybrid_model.joblib`, ejecuta:

```bash
uv run src/build_dataset.py
uv run src/train.py
```

## Nota

Proyecto de análisis deportivo y Machine Learning con fines educativos usando datos públicos del ecosistema `nflverse` mediante `nflreadpy`. Las proyecciones no constituyen asesoría financiera ni recomendaciones de apuestas.
