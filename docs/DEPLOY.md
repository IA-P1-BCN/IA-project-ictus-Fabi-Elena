# Render · tarea #27

El [Blueprint](../render.yaml) despliega la rama de entrega `main`. El estado de la
[tarea #27](https://github.com/IA-P1-BCN/IA-project-ictus-Fabi-Elena/issues/27)
depende de la comprobación de los endpoints públicos.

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
docker run --rm -p 8000:8000 -v ictus_predictions:/app/data ictus-api:local
```

La imagen instala `requirements-api.txt` y el bundle de `deploy/` verificando su SHA-256
en el build; incluye modelo y preprocesado, no dataset ni credenciales, ejecuta como
usuario no root y trae healthcheck. `curl http://127.0.0.1:8000/health` debe devolver
`logistic_balanced`. El volumen conserva `data/predictions.sqlite` entre ejecuciones.

## Despliegue y verificación

1. Conectar Render y seleccionar el repositorio del proyecto.
2. Crear un Blueprint con `render.yaml` de la rama `main`, servicio `ictus-fabi-elena`.
   La plantilla selecciona plan gratuito, región Frankfurt y despliegue automático
   desactivado. Comprobar la disponibilidad del plan al crear; no elegir uno de pago.
3. Desplegar. Todas las variables están declaradas; `PREDICTIONS_DB` vacío desactiva
   persistencia remota porque el disco gratuito no conserva SQLite de forma duradera.
4. Verificar `/health` (200 y nombre del modelo), `/docs`, un perfil ficticio en
   `/predict` (200 y versión del modelo) y una entrada inválida (422). Registrar URL, commit y resultados
   aquí y en README; solo entonces cerrar #27 y moverla a Done.

La inferencia y el instalador están cubiertos por pruebas locales. Estas pruebas no
sustituyen una verificación del servicio público. No introducir perfiles reales.
Si una futura selección utiliza Keras, revisar runtime e instancia para TensorFlow;
esta configuración corresponde únicamente al modelo sklearn ya fijado.

Fuente: [referencia oficial de Render Blueprints](https://render.com/docs/blueprint-spec).
