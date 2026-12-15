# Ictus · Clasificación con redes neuronales y MLOps

Proyecto de **Elena Almansa y Fabiana Leonardo** (Factoría F5, M2).

Prototipo educativo que clasifica registros históricos según el target `stroke`.
El dataset no contiene seguimiento prospectivo: la salida **no es diagnóstico,
riesgo futuro ni una probabilidad clínica calibrada**. La demo usa perfiles ficticios.

El [tablero de trabajo](https://github.com/orgs/IA-P1-BCN/projects/84) contiene tareas,
responsables y criterios de aceptación. Entrega final integrada en `main` mediante la
[PR #40](https://github.com/IA-P1-BCN/IA-project-ictus-Fabi-Elena/pull/40).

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
La única excepción es el paquete de inferencia seleccionado de 3,35 KB en `deploy/`,
versionado con SHA-256 para desplegar desde este repositorio privado sin otra credencial.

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
Los artefactos de entrenamiento se regeneran. Para servir el modelo seleccionado sin
reentrenar, instala el paquete verificado de `deploy/` según [DEPLOY.md](docs/DEPLOY.md).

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

El modelo tiene baja precisión y genera falsos positivos. La evaluación final del
15/12, con pesos y umbrales fijados previamente, dio recall **0,800**, precisión
**0,148**, F1 **0,250** y AUC-ROC **0,843** para la logística. La mejor red obtuvo
recall **0,780** y AUC **0,841**; su brecha train–test es de **3,21 puntos de recall**
y **2,39 de AUC**, sin superar la alerta de 5 puntos.

Métricas, matrices e interpretación de #10: [docs/GENERALIZACION.md](docs/GENERALIZACION.md).
Informe final e importancias: [docs/INFORME.md](docs/INFORME.md).
El test ya se evaluó una sola vez: no se vuelven a elegir modelos, entrenar ni ajustar
umbrales a partir de estos resultados. `python -m src.final_evaluation` reutiliza el
JSON guardado sin inferir de nuevo.

## Validación cruzada del baseline

**StratifiedKFold de 5 folds** sobre el split de entrenamiento (3.066 filas, 149
positivos), con el preprocesado ajustado dentro de cada fold y sin usar test:

| Modelo | Recall | Precisión | F1 | AUC-ROC | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| `logistic_baseline` (umbral 0,50) | 0,000 ± 0,000 | 0,000 ± 0,000 | 0,000 ± 0,000 | 0,840 ± 0,035 | 0,951 ± 0,001 |
| `logistic_balanced` (umbral 0,52) | 0,765 ± 0,118 | 0,136 ± 0,019 | 0,230 ± 0,032 | 0,838 ± 0,037 | 0,752 ± 0,016 |

El AUC medio coincide con la validación simple (0,838 frente a 0,837); el recall y el
F1 medios del modelo balanceado son algo menores (0,765 frente a 0,820; 0,230 frente a
0,255) porque el umbral se eligió en validación. Detalle en
[docs/VALIDACION_CRUZADA.md](docs/VALIDACION_CRUZADA.md); resultados:
[docs/cross_validation.json](docs/cross_validation.json).

## API local

Después de entrenar o instalar el paquete de `deploy/`:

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

## Docker

La imagen contiene la API, `src`, `requirements-api.txt` y el bundle verificado
`deploy/model-bundle.zip` (SHA-256 comprobado en el build); no incluye dataset, modelos
locales, credenciales ni MLflow. Se ejecuta como usuario no root y define un healthcheck.

```bash
docker build -t ictus-api:local .
docker run --rm -p 8000:8000 ictus-api:local
# Persistir las predicciones en un volumen:
docker run --rm -p 8000:8000 -v ictus_predictions:/app/data ictus-api:local
```

`GET /health`, `POST /predict` y `/docs` funcionan igual que en local.
`PREDICTIONS_DB=` desactiva SQLite; `MODEL_DIR` permite apuntar a otro bundle dentro
del contenedor. El modelo y el preprocesado se instalan en la imagen; no se entrena ni
describe el dataset al arrancar.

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
Paquete publicado, configuración de Render y conexión pendiente: [docs/DEPLOY.md](docs/DEPLOY.md).

## Verificación y límites pendientes

```bash
pytest -q
```

Las pruebas usan datos sintéticos, entrenan una red pequeña y comprueban persistencia,
contrato HTTP, imputación e igualdad de predicciones antes y después de guardar/cargar.
La suite completa tiene ahora **61 tests passed**. Los tests automatizados usan datos
sintéticos y no vuelven a consultar el conjunto de test real. La verificación de #22 en
clon limpio se hizo con 59 tests antes de añadir la validación cruzada (#24).

Estado de la entrega del **15/12/2026**: **26 tareas cerradas, 1 en curso y 0 pendientes**.
Fabiana tiene **12 de sus 13 tareas completadas**. #10 incluye la diferencia train–test
medida e interpretada; las curvas y EarlyStopping ya estaban entregados. La #22 se
verificó en un clon limpio con Python 3.12: 59 tests, API y demo funcionando, sin
datos ni credenciales versionados.

La única tarea de Fabiana pendiente es **#27, despliegue en Render**. El modelo está
publicado en la [release model-v0.1.0](https://github.com/IA-P1-BCN/IA-project-ictus-Fabi-Elena/releases/tag/model-v0.1.0)
y en `deploy/`; el Blueprint ya fija paquete y SHA-256. Falta conectar la cuenta,
crear el servicio y comprobar `/health` y `/predict` en una URL pública.

Todas las tareas de Elena están completadas, incluidas la validación cruzada (#24) y la
API dockerizada (#25). La entrega final y el informe con importancias están integrados;
el informe reutiliza las métricas finales registradas sin volver a consultar el test.
La única tarea abierta es **#27 Render** (Fabiana); se marcará completada cuando se
verifiquen sus endpoints remotos.

## Organización

| Ruta | Contenido |
| --- | --- |
| `src/eda.py` | EDA e informe reproducible |
| `src/keras_model.py`, `src/experiments.py` | Redes, búsqueda y selección |
| `src/tracking.py`, `src/inference.py` | MLflow y paquete de inferencia |
| `src/importance.py` | Importancias por permutación del modelo seleccionado |
| `src/cross_validation.py` | StratifiedKFold y métricas por fold del baseline |
| `src/final_evaluation.py` | Evaluación única en test con plan fijado |
| `api/` | Contrato, carga, endpoints y SQLite |
| `Dockerfile`, `.dockerignore` | Imagen de la API con bundle verificado |
| `demo/app.py` | Streamlit |
| `docs/` | EDA, experimentos, comparación, generalización, informe, demo y despliegue |
| `tests/` | Pruebas automáticas con datos sintéticos |

[Roadmap y reparto original](docs/ROADMAP.md). Ramas `feat/…`, `fix/…` o `docs/…` → PR
a `dev`. Commits en español. Las tareas se cierran cuando sus criterios se verifican;
los pasos de cierre conjunto o verificación del servicio externo permanecen abiertos.
