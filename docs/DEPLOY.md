# Render · preparación de la tarea #27

**Revisado el 14/12/2026: configuración y paquete local preparados; servicio remoto
sin verificar.** No hay conexión Render instalada en este entorno ni URL pública,
release o despliegue registrado en el repositorio. Hace falta conectar la cuenta de
Render y seleccionar el servicio/workspace autorizado antes de verificar la publicación.

El paquete local `dist/model-bundle.zip` sigue disponible y los hashes del modelo y
del preprocesado coinciden con `config.json`. SHA-256 del ZIP comprobado:
`b7019bb3ef70768bda842488c73b9e33f29f6061e1d3f1bb644cafe7e7282c73`.
Si se vuelve a empaquetar el modelo, usar el nuevo hash impreso por el comando.

La plantilla [render.yaml](../render.yaml) sirve el candidato `logistic_balanced` con
el runtime reducido [requirements-api.txt](../requirements-api.txt), Python 3.12 y
`/health` como comprobación. El entrenamiento se realiza localmente; el build remoto
instala un paquete con SHA-256 comprobado, sin descargar el dataset ni reentrenar.

## Preparar el artefacto

```bash
python -m src.experiments
python scripts/package_model.py
```

El segundo comando crea `dist/model-bundle.zip` e imprime su SHA-256. Contiene únicamente
`config.json`, modelo y preprocesado, sin CSV, base de predicciones ni credenciales.
`dist/` está ignorado por Git. Publicar ese ZIP como artefacto de una versión autorizada
o alojamiento HTTPS accesible desde Render; usar la URL de descarga directa en
`MODEL_BUNDLE_URL` y el hash impreso en `MODEL_BUNDLE_SHA256`.

El instalador rechaza hashes incorrectos, ficheros extra, rutas arbitrarias y paquetes
de más de 50 MiB descomprimidos. Solo debe instalarse un paquete generado por el proyecto.
El hash detecta cambios; no sustituye la confianza en el origen de un pickle/joblib.

## Crear o configurar el servicio

1. Conectar Render con este repositorio y usar el Blueprint de la rama `dev`.
2. Introducir URL y SHA-256 del artefacto. El Blueprint usa el plan gratuito y no
   configura despliegue automático. Confirmar que ese plan sigue disponible al crear
   el servicio; no seleccionar un plan de pago sin autorización.
3. Ejecutar el despliegue y comprobar `/health`, `/docs` y el ejemplo ficticio del
   README en `/predict`. Comprobar además que un cuerpo inválido devuelve 422.
4. Documentar aquí la URL y el resultado de esas comprobaciones antes de cerrar #27.

La persistencia se desactiva en este Blueprint: SQLite local no es almacenamiento
duradero en un servicio sin disco persistente. #26 queda disponible y comprobado en
local. Para persistencia remota habrá que configurar un almacenamiento autorizado.

Si una futura selección elige Keras, `requirements-api.txt` y el tamaño de instancia
necesitan revisión para incluir TensorFlow/Keras; esta plantilla está preparada para
el candidato sklearn actual. No cargar perfiles reales en la demo pública.

Fuente: [referencia oficial de Render Blueprints](https://render.com/docs/blueprint-spec).
