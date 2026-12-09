# Ictus · Clasificación con redes neuronales y MLOps

Proyecto de **Elena Almansa** y **Fabiana Leonardo** (Factoría F5, M2).

## Contexto

El hospital F5 quiere un prototipo que reciba los datos clínicos de un paciente antes
de la consulta y lo clasifique según si ha sufrido un ictus. El dataset indica si cada
paciente tuvo un ictus, no lo que le ocurrió después: es un ejercicio de
**clasificación**, no una predicción causal ni de riesgo futuro. Demostrar riesgo
futuro necesitaría otros datos y otra validación.

**Aviso por desbalance:** solo alrededor del **5 %** de los pacientes del dataset ha
tenido un ictus. Un modelo que diga siempre «no» acierta el 95 % y no sirve. La métrica
principal es el **recall de la clase positiva** (de los que sí tuvieron un ictus,
cuántos detectamos) sin que la precisión se hunda. También se informa F1 y AUC-ROC.

## Dataset

[Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)
(`fedesoriano/stroke-prediction-dataset`): 5.110 pacientes y 12 columnas.

- La descripción de cada columna está en Kaggle.
- `scripts/download_data.py` descarga el CSV en `data/stroke.csv`.
- El CSV **no se versiona** en Git.

```bash
python scripts/download_data.py
```

## Estructura del repositorio

```text
proyecto-ictus/
├── data/                  # CSV descargado (no se versiona)
├── notebooks/             # EDA y experimentos
├── src/
│   ├── preprocesado.py    # DataFrame → X listo para el modelo
│   └── train.py           # entrena, evalúa, guarda y registra en MLflow
├── api/                   # FastAPI: /health y /predict
├── modelos/               # modelo, preprocesado y configuración guardados
├── tests/                 # pytest
├── docs/                  # roadmap, informe y evidencias
├── scripts/               # utilidades (descarga del dataset)
├── requirements.txt
├── .env.example
└── .gitignore
```

## Entorno

Requiere **Python 3.12 o posterior** (el entorno previsto es Python 3.14) y TensorFlow
2.22 / Keras 3.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

## Hoja de ruta

| Hito | Contenido | Estado |
| --- | --- | --- |
| 1 | Repositorio, Kanban, EDA corto y baseline con scikit-learn | En curso |
| 2 | Red neuronal densa con Keras y comparación con el baseline | Pendiente |
| 3 | MLflow con al menos cinco experimentos registrados | Pendiente |
| 4 | API FastAPI operativa en local | Pendiente |
| 5 | README e informe completos y demo ensayada | Pendiente |

El detalle de tareas, criterios de aceptación y reparto está en
[docs/ROADMAP.md](docs/ROADMAP.md).

## Reparto

| Elena | Fabiana |
| --- | --- |
| Estructura, preprocesado y baseline | Dataset, EDA y red Keras |
| Desbalance, comparación y regla de elección | MLflow y registro de experimentos |
| FastAPI y tests | Carga del modelo, Streamlit y demo |
| Informe, cierre y extras de Docker/CV | Extras de Optuna, base de datos y despliegue |

El tablero Kanban está en el [GitHub Project #84](https://github.com/orgs/IA-P1-BCN/projects/84)
y se actualiza con cada tarea.

## Métricas

Resultados en **validación** (umbral 0,5). El test queda reservado y se evaluará una
sola vez al final:

| Modelo | Recall (positiva) | Precisión | F1 | AUC-ROC |
| --- | ---: | ---: | ---: | ---: |
| Dummy (siempre no) | 0,000 | 0,000 | 0,000 | 0,500 |
| Baseline (regresión logística) | 0,000 | 0,000 | 0,000 | 0,841 |
| Red densa Keras | — | — | — | — |

**Lectura del baseline:** la regresión logística predice todo negativo con umbral 0,5:
recall 0,000 y accuracy 0,951, igual que el dummy. Es exactamente la trampa del
desbalance que advierte el enunciado. El AUC-ROC de 0,841 indica que las
probabilidades ordenan razonablemente bien, pero el umbral de 0,5 no es útil para la
clase positiva; el tratamiento se aborda en la tarea #11. El protocolo completo está
en [docs/BASELINE.md](docs/BASELINE.md).

Reproducir el baseline y su comparación:

```bash
python -m src.train
```

Guarda modelo, preprocesado, `metrics.json` y `comparison.json` en `modelos/baseline/`
(ignorado por Git).

También se incluirán la matriz de confusión, las curvas de pérdida y las variables
con más peso.

## Límites

- Los datos son históricos y no representan riesgo futuro.
- El desbalance exige tratar la clase positiva con `class_weight`, sobremuestreo o
  ajuste de umbral; se justificará la opción elegida.
- La diferencia entre train y test se informará; si supera 5 puntos se explicará como
  señal de alarma, no se ajustará mirando el test.

## Estado actual

Estructura, README, roadmap, descarga del dataset, tablero Kanban, preprocesado común,
baseline de regresión logística y comparación inicial con el dummy completados. El
siguiente paso es cerrar el EDA (#3–#5) y tratar el desbalance (#11) antes de la red
Keras.
