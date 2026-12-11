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
| 3 | MLflow con al menos cinco experimentos registrados | En curso |
| 4 | API FastAPI operativa en local | En curso |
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

Resultados en **validación**. El test queda reservado y se evaluará una sola vez al
final:

| Modelo | Recall (positiva) | Precisión | F1 | AUC-ROC | Umbral |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dummy (siempre no) | 0,000 | 0,000 | 0,000 | 0,500 | 0,50 |
| Baseline sin tratar | 0,000 | 0,000 | 0,000 | 0,841 | 0,50 |
| Regresión logística balanceada | **0,820** | 0,151 | 0,255 | 0,837 | 0,52 |
| Red densa Keras | — | — | — | — | — |

**Lectura:** el baseline sin tratar predice todo negativo (accuracy 0,951, recall
0,000): es la trampa del desbalance. Al aplicar `class_weight="balanced"` y elegir el
umbral **0,52** (el mayor que alcanza recall ≥ 0,80 en validación, maximizando
precisión), el recall sube a **0,820** (41 de 50 positivos) con precisión 0,151. La
precisión sigue siendo baja: el modelo genera falsos positivos, pero prioriza no dejar
pasar ictus. Detalle en [docs/BASELINE.md](docs/BASELINE.md) y
[docs/DESBALANCE.md](docs/DESBALANCE.md).

Reproducir baseline y tratamiento:

```bash
python -m src.train       # baseline + dummy
python -m src.desbalance  # class_weight + umbral
```

Los artefactos quedan en `modelos/baseline/` y `modelos/desbalance/` (ignorados por
Git). Todavía se incluirán la matriz de confusión, las curvas de pérdida y las
variables con más peso.

## API

Genera el modelo y arranca la API:

```bash
python -m src.desbalance
uvicorn api.app:app --host 127.0.0.1 --port 8000 --reload
```

- `GET /health`: estado del modelo, umbral y número de variables.
- `POST /predict`: recibe los datos del paciente y devuelve clase, etiqueta y probabilidad.
- `GET /docs`: documentación interactiva generada por FastAPI.

Ejemplo:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "gender": "Male", "age": 67, "hypertension": 0, "heart_disease": 1,
  "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
  "avg_glucose_level": 228.69, "bmi": 36.6, "smoking_status": "formerly smoked"
}'
```

Respuesta:

```json
{"prediccion":1,"etiqueta":"ictus","probabilidad":0.817164,"umbral":0.52,"modelo":"RegresionLogisticaBalanceada"}
```

La API usa `MODEL_DIR` (por defecto `modelos/desbalance`). Si no existen los artefactos,
`/health` y `/predict` devuelven 503 e indican ejecutar `python -m src.desbalance`.

## Regla de elección del modelo final

Se elige **solo con métricas de validación**; el test se evalúa una vez al final:

1. Se descartan los modelos con **recall < 0,80**.
2. Si ninguno lo alcanza, se elige el de **mayor recall**.
3. Entre los candidatos, se elige el de **mayor precisión**.
4. Desempate: **F1** y después **AUC-ROC**.

La regla está implementada en `src/selection.py` y documentada en
[docs/SELECCION_MODELO.md](docs/SELECCION_MODELO.md). Aplicada a los resultados
actuales, el candidato es la regresión logística balanceada con umbral 0,52. Cuando
estén los experimentos de MLflow (#13–#14) y la red Keras (#9–#12), se aplicará la
misma regla sin tocar el test.

## Límites

- Los datos son históricos y no representan riesgo futuro.
- El desbalance exige tratar la clase positiva con `class_weight`, sobremuestreo o
  ajuste de umbral; se justificará la opción elegida.
- La diferencia entre train y test se informará; si supera 5 puntos se explicará como
  señal de alarma, no se ajustará mirando el test.

## Estado actual

Estructura, README, roadmap, descarga del dataset, tablero Kanban, preprocesado común,
baseline de regresión logística, comparación con el dummy, tratamiento del desbalance
(`class_weight="balanced"` + umbral 0,52), regla de elección del modelo final y API
FastAPI (`/health` y `/predict`) completados. El siguiente paso es cerrar el EDA
(#3–#5), construir la red Keras (#9–#10), registrar los experimentos de MLflow
(#13–#14) y probar la API (#17/#19).
