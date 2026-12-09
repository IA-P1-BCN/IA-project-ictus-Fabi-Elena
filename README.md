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

La evaluación se hará sobre una única partición de test, elegida con validación:

| Modelo | Recall (positiva) | Precisión | F1 | AUC-ROC |
| --- | ---: | ---: | ---: | ---: |
| Baseline (regresión logística) | — | — | — | — |
| Red densa Keras | — | — | — | — |

También se incluirán la matriz de confusión, las curvas de pérdida y las variables
con más peso.

## Límites

- Los datos son históricos y no representan riesgo futuro.
- El desbalance exige tratar la clase positiva con `class_weight`, sobremuestreo o
  ajuste de umbral; se justificará la opción elegida.
- La diferencia entre train y test se informará; si supera 5 puntos se explicará como
  señal de alarma, no se ajustará mirando el test.

## Estado actual

Estructura inicial, README, roadmap, descarga del dataset y tablero Kanban creados.
El siguiente paso es el EDA y el baseline del Hito 1.
