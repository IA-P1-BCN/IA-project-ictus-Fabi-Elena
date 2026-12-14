# Ictus · Clasificación con redes neuronales y MLOps

Proyecto de **Elena Almansa y Fabiana Leonardo** (Factoría F5, M2).

Prototipo educativo que clasifica registros históricos según el target `stroke`.
El dataset no contiene seguimiento prospectivo: la salida **no es diagnóstico,
riesgo futuro ni una probabilidad clínica calibrada**. La demo usa perfiles ficticios.

El [tablero de trabajo](https://github.com/orgs/IA-P1-BCN/projects/84) contiene tareas,
responsables y criterios de aceptación. Desarrollo en `dev`; entrega final a `main`
después de la evaluación y revisión conjunta.

## Instalación

Entorno verificado: Python **3.12**, TensorFlow 2.22, Keras 3 y MLflow 3. Las versiones
del experimento están en [docs/experiments.json](docs/experiments.json).

```bash
git clone https://github.com/IA-P1-BCN/IA-project-ictus-Fabi-Elena.git
cd IA-project-ictus-Fabi-Elena
git switch dev
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.lock.txt
cp .env.example .env
```

Si usas `uv`: `uv venv --python 3.12 .venv` y
`uv pip install --python .venv/bin/python -r requirements.lock.txt`.
`requirements.txt` describe dependencias directas; el lock fija su resolución.

## Datos y EDA

[Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset):
5.110 filas, 12 columnas, 249 positivos (4,87 %) y 201 IMC ausentes.
El script comprueba forma, columnas, IDs únicos y target binario antes de guardar.

```bash
python scripts/download_data.py
python -m src.eda
```

Si Kaggle no es accesible desde Python, descarga el ZIP original desde su web y usa
`python scripts/download_data.py --archive /ruta/al/stroke.zip`.
Diccionario, nulos, gráficos y decisiones: [docs/eda.md](docs/eda.md).
Las relaciones se exploran solo en train. CSV, caché, modelos, base de datos de
predicciones y runs de MLflow **no se suben a Git**; los informes contienen agregados.

## Entrenamiento, búsqueda y MLflow

```bash
python -m src.experiments
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

El primer comando ejecuta **siete experimentos**: regresión logística sin tratar,
regresión balanceada y cinco redes densas con distintas capas, Dropout y learning
rate. Cada run guarda parámetros, recall, precisión, F1, AUC-ROC, accuracy, umbral,
curvas y un modelo MLflow pyfunc con preprocesado incluido. La búsqueda propia cumple
la opción de #23. La UI está en <http://127.0.0.1:5000>.

- Split estratificado 60/20/20 y semilla 42: 3.066 train, 1.022 validación y 1.022 test.
- Imputación, escalado, one-hot y pesos de clase se ajustan **solo con train**.
- Redes: ReLU, Dropout, salida sigmoide, Adam, entropía cruzada binaria y EarlyStopping
  con paciencia 10 y restauración de los mejores pesos.
- Se eligen arquitectura y umbral con validación. El test no se usa en este comando.
- `MLFLOW_TRACKING_URI` y `MLFLOW_EXPERIMENT_NAME` se leen de `.env`; el valor local
  recomendado es `sqlite:///mlflow.db`. Si conservas un `.env` antiguo con `file:./mlruns`,
  cambia esa variable al nuevo backend antes de ejecutar.

Resultados reales y curvas: [docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md).
Comparación baseline vs Keras revisada: [docs/COMPARACION.md](docs/COMPARACION.md).
Resumen con versiones, IDs de runs y métricas: [docs/experiments.json](docs/experiments.json).
Modelo candidato para servir: `modelos/selected/` (`config.json`, modelo y preprocesado).
Los artefactos locales se regeneran, no se descargan del repositorio.

Para reproducir por separado el trabajo previo de Elena:

```bash
python -m src.train
python -m src.desbalance
```

### Regla de selección

Se priorizan modelos con recall ≥ 0,80; entre ellos, mayor precisión, después F1 y
AUC-ROC. Si ninguno llega a 0,80, se elige el de mayor recall. Implementación en
`src/selection.py`, conservada y aplicada a los siete runs. Detalle:
[docs/SELECCION_MODELO.md](docs/SELECCION_MODELO.md).

### Comparación baseline vs Keras

Revisión de #12 en [docs/COMPARACION.md](docs/COMPARACION.md). Con la misma validación,
la mejor red (`keras_64_32_dropout`) empata en recall (0,820) pero no mejora precisión
ni F1; la regla elige `logistic_balanced`. No hay evidencia de superioridad de Keras en
esta comparación.

El candidato tiene baja precisión y genera falsos positivos. La elección reutiliza
validación y requiere evaluación independiente. La evaluación única del test y las
importancias quedan para #20. No se ajustará el modelo después de mirar el test.

## API local

Después de entrenar:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- `GET /health`: 200 si el modelo está cargado; 503 si falta o falla su integridad.
- `POST /predict`: clase, puntuación, umbral, nombre y versión del modelo.
- Swagger: <http://127.0.0.1:8000/docs>.
- Datos inválidos: 422. Se rechazan categorías desconocidas, valores no finitos,
  rangos inválidos y campos extra. `bmi: null` usa la imputación de entrenamiento.

Ejemplo **ficticio**:

```bash
curl -sS http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"gender":"Female","age":65,"hypertension":1,"heart_disease":0,"ever_married":"Yes","work_type":"Private","Residence_type":"Urban","avg_glucose_level":140,"bmi":28,"smoking_status":"never smoked"}'
```

`MODEL_DIR=modelos/selected` apunta a un paquete generado por este proyecto. Los
hashes detectan corrupción, pero no hacen confiable un archivo de terceros: carga
únicamente artefactos propios, porque joblib utiliza pickle.

## Demo y persistencia

```bash
streamlit run demo/app.py --server.address 127.0.0.1
```

Abre <http://127.0.0.1:8501>, introduce un perfil ficticio y pulsa **Clasificar perfil
ficticio**. La demo usa el mismo servicio de inferencia que la API, admite IMC ausente
y muestra clase, puntuación y umbral. El aviso distingue la puntuación del riesgo futuro.

API y demo guardan las entradas ficticias y resultados en SQLite cuando
`PREDICTIONS_DB=data/predictions.sqlite`. Se registran fecha UTC, entrada JSON, clase,
puntuación, umbral y versión del modelo. Configura `PREDICTIONS_DB=` para desactivarlo.
Si la escritura falla, se informa del error en lugar de confirmar una predicción guardada.

Consulta de comprobación, sin mostrar entradas:

```bash
python -c 'import sqlite3; c=sqlite3.connect("data/predictions.sqlite"); print(c.execute("SELECT id, created_at, prediction, probability, model FROM predictions ORDER BY id DESC LIMIT 5").fetchall())'
```

Guion de presentación: [docs/DEMO.md](docs/DEMO.md).
Preparación de Render y estado pendiente: [docs/DEPLOY.md](docs/DEPLOY.md).

## Verificación y límites pendientes

```bash
pytest -q
```

Las pruebas usan datos sintéticos, entrenan una red pequeña y comprueban persistencia,
contrato HTTP, imputación e igualdad de predicciones antes y después de guardar/cargar.
Los tests automatizados no consumen el test reservado del dataset.

Estado revisado el **14/12/2026**: **21 tareas cerradas, 2 en curso y 4 pendientes**.
Elena completó la comparación (#12, PR #35), la revisión de endpoints (#16) y la
verificación de tests (#19) el 11/12; registró **51 tests passed** en la suite completa.

De Fabiana quedan dos tareas abiertas:

- **#10:** medir e interpretar la diferencia train–test junto a la evaluación final
  de #20. La comparación y selección de #12 ya están confirmadas; falta esa medición,
  no rehacer las curvas ni el entrenamiento.
- **#27:** conectar Render, publicar el paquete preparado, configurar el servicio y
  comprobar `/health` y `/predict` en una URL pública. El paquete local está listo;
  todavía no consta una URL ni una release con el artefacto en este repositorio.

El cierre conjunto mantiene pendientes la evaluación final en test con importancias
e interpretación (#20) y el PR de entrega `dev` → `main` (#22). Los extras de
validación cruzada (#24) y Docker (#25) corresponden a Elena.
Render requiere un servicio autorizado y validación de su URL; no se presenta como
desplegado hasta comprobar `/health` y `/predict` en remoto.

## Organización

| Ruta | Contenido |
| --- | --- |
| `src/eda.py` | EDA e informe reproducible |
| `src/keras_model.py`, `src/experiments.py` | Redes, búsqueda y selección |
| `src/tracking.py`, `src/inference.py` | MLflow y paquete de inferencia |
| `api/` | Contrato, carga, endpoints y SQLite |
| `demo/app.py` | Streamlit |
| `docs/` | EDA, experimentos, demo y despliegue |
| `tests/` | Pruebas automáticas con datos sintéticos |

[Roadmap y reparto original](docs/ROADMAP.md). Ramas `feat/…`, `fix/…` o `docs/…` → PR
a `dev`. Commits en español. Las tareas se cierran cuando sus criterios se verifican;
los pasos que dependen de la evaluación final o del servicio externo permanecen abiertos.
