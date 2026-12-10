# Guion de demo · 5 minutos

1. **Contexto (30 s).** Proyecto educativo de clasificación histórica. No estima riesgo
   futuro ni sustituye una valoración clínica. Mostrar el desbalance: 249/5.110 positivos.
2. **Datos (45 s).** Abrir `docs/eda.md`: nulos de IMC, diferencias en train, exclusión de
   ID y preprocesado ajustado exclusivamente con entrenamiento.
3. **Experimentos (60 s).** Abrir MLflow local y `docs/EXPERIMENTOS.md`. Comparar dos
   baselines y cinco redes; mostrar parámetros, curvas, recall y precisión. Explicar
   la regla de selección y los falsos positivos. El test sigue reservado.
4. **Uso (90 s).** En Streamlit, mantener el perfil ficticio inicial y clasificarlo.
   Mostrar clase, puntuación y umbral; activar IMC desconocido y repetir. La ausencia
   usa el mismo imputador de entrenamiento. Mostrar el aviso de almacenamiento local.
5. **API y datos inválidos (45 s).** Abrir `/docs`, ejecutar `/health` y el ejemplo ficticio
   de `/predict`. Enviar `age: -1` para mostrar el error 422. Ejecutar la consulta de
   SQLite del README y comprobar que las entradas inválidas no generan filas.
6. **Límites y cierre (30 s).** Datos históricos, pocos positivos y categorías minoritarias,
   puntuaciones no calibradas, selección repetida sobre validación. Explicar que la
   evaluación final y el despliegue remoto se informarán únicamente cuando se verifiquen.

## Preparación

```bash
python scripts/download_data.py
python -m src.eda
python -m src.experiments
pytest -q
```

En tres terminales con el entorno activado:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
uvicorn api.main:app --host 127.0.0.1 --port 8000
streamlit run demo/app.py --server.address 127.0.0.1
```

Comprobar el candidato antes de la sesión. No volver a entrenar durante la presentación.
No introducir datos reales ni publicar la base de predicciones. Si falta el paquete,
la API devuelve 503 y Streamlit indica que el modelo todavía no está preparado.
