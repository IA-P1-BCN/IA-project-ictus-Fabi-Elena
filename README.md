# Ictus · Clasificación con redes neuronales y MLOps

Proyecto de **Elena Almansa y Fabiana Leonardo** (Factoría F5, M2).

Prototipo educativo que clasifica registros históricos según el target `stroke`.
El dataset no contiene seguimiento prospectivo: la salida **no es diagnóstico,
riesgo futuro ni una probabilidad clínica calibrada**. La demo usa perfiles ficticios.

**[Probar la API pública](https://ictus-fabi-elena-dj7o.onrender.com/docs)** ·
[Estado del servicio](https://ictus-fabi-elena-dj7o.onrender.com/health)

En Swagger, abre **POST /predict → Try it out → Execute**. El ejemplo ficticio
ya está preparado. Si el servicio gratuito está inactivo, el primer acceso puede
tardar un minuto. La API pública tiene desactivado el guardado en SQLite.

**Resultado principal.** En test, la regresión logística balanceada identificó
40 de 50 positivos y generó 230 falsos positivos. El umbral 0,52 se fijó en
validación. La mejor red Keras igualó el recall en validación, con una precisión
ligeramente menor.

[Informe final](docs/INFORME.md) · [Comparación de los siete modelos](docs/COMPARACION.md) ·
[Demo de cinco minutos](docs/DEMO.md) · [27 tareas completadas](https://github.com/IA-P1-BCN/IA-project-ictus-Fabi-Elena/issues?q=is%3Aissue%20is%3Aclosed)

## Instalación y demo sin entrenamiento

La entrega está en `main`. El paquete incluido permite probar la API y Streamlit
sin descargar datos ni entrenar. Para ejecutar solo la API también puedes usar
[Docker](#docker).

```bash
git clone https://github.com/IA-P1-BCN/IA-project-ictus-Fabi-Elena.git
cd IA-project-ictus-Fabi-Elena
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.lock.txt
cp .env.example .env
python scripts/install_bundle.py --archive deploy/model-bundle.zip --sha256 b7019bb3ef70768bda842488c73b9e33f29f6061e1d3f1bb644cafe7e7282c73
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Abre [Swagger](http://127.0.0.1:8000/docs), despliega **POST /predict** y pulsa
**Try it out → Execute**. Con el perfil ficticio de ejemplo, el paquete devuelve
clase **1**, puntuación **0,7303** y versión `85c90a55270fc389`. Para probar la
[demo visual](#demo-y-persistencia), abre otra terminal y activa el mismo entorno.

Usamos Python **3.12**, TensorFlow 2.22, Keras 3 y MLflow 3. Con `uv`, crea el
entorno con `uv venv --python 3.12 .venv` e instala las dependencias con
`uv pip install --python .venv/bin/python -r requirements.lock.txt`.
`requirements.txt` recoge las dependencias directas y el lock fija las versiones.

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
versionado con SHA-256 para desplegar desde el repositorio sin descargar otros archivos.

## Entrenamiento, búsqueda y MLflow

```bash
python -m src.experiments --output modelos/replica/experiments --report modelos/replica/docs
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
El comando anterior guarda los nuevos informes en `modelos/replica/docs/` y el modelo
de la réplica en `modelos/replica/selected/`. Así se conservan los resultados de la
entrega y el paquete instalado en `modelos/selected/`. La ejecución sin estos
argumentos sobrescribe los informes de validación y el modelo local de la demo.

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

El AUC medio se aproxima al de validación (0,838 frente a 0,837). El recall medio
es menor (0,765 frente a 0,820) y varía entre 0,567 y 0,867. Cada fold contiene
solo 29 o 30 positivos. Consulta el diseño en
[docs/VALIDACION_CRUZADA.md](docs/VALIDACION_CRUZADA.md); resultados:
[docs/cross_validation.json](docs/cross_validation.json).

## API local

Con el paquete de `deploy/` instalado y el entorno activado, inicia la API con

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
docker run --rm -p 127.0.0.1:8000:8000 ictus-api:local
# O bien, para conservar las predicciones entre ejecuciones
docker run --rm -p 127.0.0.1:8000:8000 -v ictus_predictions:/app/data ictus-api:local
```

`GET /health`, `POST /predict` y `/docs` funcionan igual que en local.
`PREDICTIONS_DB=` desactiva SQLite; `MODEL_DIR` permite apuntar a otro bundle dentro
del contenedor. La imagen incluye el modelo y el preprocesado. El arranque no requiere el dataset.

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
[Configuración y comprobaciones de Render](docs/DEPLOY.md).

## Verificación de la entrega

```bash
python -m pytest -q
```

**67 pruebas superadas el 16/12/2026** en local y en un clon limpio con Python 3.12.14.
La suite cubre preprocesado, entrenamiento de una red pequeña, selección, persistencia,
contrato HTTP y demo. Usa datos sintéticos y comprueba el paquete distribuido con un
perfil ficticio. No repite la evaluación del test real.

La [PR #40](https://github.com/IA-P1-BCN/IA-project-ictus-Fabi-Elena/pull/40) integró
la entrega en `main`. Las PR [#42](https://github.com/IA-P1-BCN/IA-project-ictus-Fabi-Elena/pull/42)
y [#44](https://github.com/IA-P1-BCN/IA-project-ictus-Fabi-Elena/pull/44) añadieron
validación cruzada y Docker. La [PR #46](https://github.com/IA-P1-BCN/IA-project-ictus-Fabi-Elena/pull/46)
incorporó la versión [desplegada y verificada en Render](docs/DEPLOY.md).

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
a `dev` y PR de entrega de `dev` a `main`. Commits en español.
