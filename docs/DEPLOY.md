# Render · tarea #27

**[Abrir la API en Swagger](https://ictus-fabi-elena-dj7o.onrender.com/docs)** ·
[Comprobar el servicio](https://ictus-fabi-elena-dj7o.onrender.com/health)

Publicación verificada el **16/12/2026** en el servicio `ictus-fabi-elena`, plan
gratuito, región Frankfurt. El [Blueprint](../render.yaml) desplegó la rama
`main` en el [commit cf5b43f](https://github.com/IA-P1-BCN/IA-project-ictus-Fabi-Elena/commit/cf5b43fed8551ca6368a5003a9982547847492cf)
de la PR #46. Tras un periodo de inactividad, el primer acceso puede tardar un minuto.

## Verificación pública

Comprobaciones sin autenticación en <https://ictus-fabi-elena-dj7o.onrender.com>.
En Swagger, abre **POST /predict → Try it out → Execute** para repetir la
prueba con el perfil ficticio del [README](../README.md#api-local).

| Petición | HTTP | Resultado observado |
| --- | ---: | --- |
| `GET /` | 200 tras redirección | Abre `/docs` |
| `GET /health` | 200 | `ok`, modelo `logistic_balanced` |
| `GET /docs` y `GET /openapi.json` | 200 | Swagger y contrato de la API con perfil de ejemplo |
| `POST /predict` | 200 | Clase 1, puntuación 0,730300 y umbral 0,52 |
| `POST /predict` con `bmi: null` | 200 | Clase 1 y puntuación 0,730365 |
| `POST /predict` con `age: -1` | 422 | Error de validación en `body.age` |

Las dos predicciones coinciden con la versión local `85c90a55270fc389`. Se
comprobó la presencia de `PYTHON_VERSION`, `MODEL_DIR`, `MODEL_BUNDLE_SHA256` y
`PREDICTIONS_DB` en Render. El Blueprint fija la última a una cadena vacía para
desactivar SQLite. Utilizar solo perfiles ficticios. El despliegue automático
de cambios de código está desactivado.

## Artefacto listo

[Release model-v0.1.0](https://github.com/IA-P1-BCN/IA-project-ictus-Fabi-Elena/releases/tag/model-v0.1.0):
`model-bundle.zip` y `model-bundle.sha256`. GitHub confirma el SHA-256 del asset:
`b7019bb3ef70768bda842488c73b9e33f29f6061e1d3f1bb644cafe7e7282c73`.

Para que el despliegue no dependa del acceso a la release, el mismo paquete de **3.350 bytes** está en
[deploy/](../deploy/). Contiene solo modelo, preprocesado y manifiesto, sin CSV,
base de predicciones ni credenciales. Render lo obtiene al clonar el repo autorizado.

El [Blueprint](../render.yaml) usa Python 3.12 y el runtime reducido de sklearn,
instala el ZIP local comprobando SHA-256 y sirve `logistic_balanced`, umbral 0,52.
No descarga el dataset ni reentrena. URL y hash no requieren entrada manual.

Para instalar localmente sin entrenar:

```bash
python scripts/install_bundle.py --archive deploy/model-bundle.zip --sha256 b7019bb3ef70768bda842488c73b9e33f29f6061e1d3f1bb644cafe7e7282c73
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

El instalador rechaza hashes incorrectos, ficheros extra, rutas arbitrarias y paquetes
de más de 50 MiB descomprimidos. Solo debe instalarse un paquete propio: los hashes
detectan cambios, pero no hacen confiable un pickle/joblib de terceros.

## Docker local

```bash
docker build -t ictus-api:local .
docker run --rm -p 127.0.0.1:8000:8000 -v ictus_predictions:/app/data ictus-api:local
```

La imagen instala `requirements-api.txt` y el bundle de `deploy/` verificando su SHA-256
en el build; incluye modelo y preprocesado, no dataset ni credenciales, ejecuta como
usuario no root y trae healthcheck. `curl http://127.0.0.1:8000/health` debe devolver
`logistic_balanced`. El volumen conserva `data/predictions.sqlite` entre ejecuciones.

## Reproducción del despliegue

1. Conectar Render y seleccionar el repositorio del proyecto.
2. Crear un Blueprint con `render.yaml` de la rama `main`, servicio `ictus-fabi-elena`.
   La plantilla selecciona plan gratuito, región Frankfurt y despliegue automático
   desactivado. Comprobar la disponibilidad del plan al crear; no elegir uno de pago.
3. Desplegar. Todas las variables están declaradas; `PREDICTIONS_DB` vacío desactiva
   persistencia remota porque el disco gratuito no conserva SQLite de forma duradera.
4. Repetir las comprobaciones de la tabla y comparar la versión del modelo
   con los primeros 16 caracteres del SHA-256 de su `config.json`.

Si una futura selección utiliza Keras, revisar runtime e instancia para TensorFlow;
esta configuración corresponde únicamente al modelo sklearn ya fijado.

Fuente: [referencia oficial de Render Blueprints](https://render.com/docs/blueprint-spec).
