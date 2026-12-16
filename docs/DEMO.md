# Guion de demo · 5 minutos

## Acceso directo

Para mostrar la API sin instalar nada, abre [Swagger en Render](https://ictus-fabi-elena-dj7o.onrender.com/docs)
y prueba el ejemplo del paso 5. Abre el enlace antes de presentar para dar tiempo
al arranque del servicio gratuito. La demo de Streamlit y la consulta de SQLite
se ejecutan en local.

## Preparación

Desde la raíz del proyecto con el [entorno instalado](../README.md#instalación-y-demo-sin-entrenamiento),
prepara el modelo que se evaluó el 15 de diciembre. El paquete permite presentar
el proyecto sin conexión a Kaggle y sin repetir el entrenamiento.

```bash
source .venv/bin/activate
python scripts/install_bundle.py --archive deploy/model-bundle.zip --sha256 b7019bb3ef70768bda842488c73b9e33f29f6061e1d3f1bb644cafe7e7282c73
python -m pytest -q
```

Ejecuta cada servicio en una terminal distinta con el entorno activado.

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
streamlit run demo/app.py --server.address 127.0.0.1
```

Si tienes los siete runs en local, abre también MLflow con
`mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000`.
En un clon nuevo, muestra la [tabla de experimentos y las curvas](EXPERIMENTOS.md)
y los [IDs de los runs](experiments.json). La base de MLflow es local.

## Presentación

1. **Contexto · 30 s.** De 5.110 registros históricos, solo 249 son positivos.
   Un clasificador que siempre dice «no» acierta el 95,1 % y no identifica
   ningún positivo. Por eso priorizamos el recall.
2. **Datos · 45 s.** Mostrar el [EDA](eda.md) y los 201 IMC ausentes. Explicar
   la exclusión del ID y el ajuste del preprocesado solo con entrenamiento.
3. **Selección · 60 s.** Comparar las dos regresiones y las cinco redes en
   [validación](COMPARACION.md). La mejor red y la logística balanceada detectan
   41 de 50 positivos. La logística obtiene una precisión ligeramente mayor.
   Fijamos el modelo y el umbral 0,52 antes de evaluar el test.
4. **Demo · 90 s.** En [Streamlit](http://127.0.0.1:8501), pulsar **Clasificar
   perfil ficticio** con los valores iniciales. La puntuación del 73,0 % supera
   el umbral del 52,0 % y da clase 1. Es una puntuación de clasificación histórica.
   Marcar **IMC desconocido** y repetir para mostrar la imputación.
5. **API · 45 s.** Abrir [Swagger](http://127.0.0.1:8000/docs). Ejecutar
   `GET /health` y `POST /predict` con **Try it out → Execute**. Cambiar
   `age` a `-1` para mostrar el error 422. Con SQLite local activado, comprobar
   mediante la [consulta del README](../README.md#demo-y-persistencia) que la
   petición inválida no añadió una fila.
6. **Resultados y límites · 30 s.** Mostrar la [matriz final](INFORME.md).
   En test se identificaron 40 de 50 positivos. Hubo 10 falsos negativos y
   230 falsos positivos. La precisión fue del 14,8 %. El prototipo no sirve para
   diagnosticar ni estimar riesgo futuro. Usar exclusivamente perfiles ficticios.
