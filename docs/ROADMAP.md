# Roadmap · Ictus con redes neuronales y MLOps

Este plan reúne los cinco hitos y las ampliaciones de nivel medio y avanzado.
Las [27 tareas cerradas](https://github.com/IA-P1-BCN/IA-project-ictus-Fabi-Elena/issues?q=is%3Aissue%20is%3Aclosed)
muestran los criterios de aceptación y responsables de cada tarea. El equipo
también dispone del [tablero interno](https://github.com/orgs/IA-P1-BCN/projects/84).

## Hito 1 · Repositorio, EDA y baseline

| Tarea | Responsable | Criterios de aceptación |
| --- | --- | --- |
| Estructura del repo y entorno | Elena | Carpetas, `requirements.txt`, `.gitignore`, `.env.example`, README y scripts |
| Tablero Kanban y reparto | Elena | Project creado, tareas con criterios y responsables |
| Descargar y documentar el dataset | Fabiana | `data/stroke.csv`, 5.110 filas, columnas y target documentados |
| EDA: target, nulos y relaciones | Fabiana | Distribución del target, nulos y variables más relacionadas con el ictus |
| Informe corto del EDA | Fabiana | Gráficos y conclusiones en notebook o `docs/eda.md` |
| Preprocesado común | Elena | `src/preprocesado.py` recibe un DataFrame y devuelve X listo |
| Baseline con regresión logística | Elena | Métricas de recall, precisión, F1 y AUC-ROC |
| Validación y comparación inicial | Elena | Split train/validación y tabla de resultados del baseline |

## Hito 2 · Red neuronal densa con Keras

| Tarea | Responsable | Criterios de aceptación |
| --- | --- | --- |
| Red densa con Keras | Fabiana | Arquitectura densa con Dropout y compilación reproducible |
| EarlyStopping y curvas de pérdida | Fabiana | EarlyStopping, curvas de train/validación y control del overfitting |
| Tratamiento del desbalance | Elena | `class_weight`, sobremuestreo o umbral, con justificación |
| Comparación baseline vs red | Elena | Tabla con las mismas métricas para ambos modelos |

## Hito 3 · MLflow

| Tarea | Responsable | Criterios de aceptación |
| --- | --- | --- |
| Configurar tracking y experimento | Fabiana | `MLFLOW_TRACKING_URI`, experimento y registro de ejecuciones |
| Registrar al menos 5 experimentos | Fabiana | Parámetros, métricas homogéneas y paquete del modelo en cada run |
| Regla de elección del modelo final | Elena | Regla escrita en README basada en validación, no en test |

## Hito 4 · Modelo usable

| Tarea | Responsable | Criterios de aceptación |
| --- | --- | --- |
| API FastAPI `/health` y `/predict` | Elena | Endpoints funcionales y documentados |
| Carga de modelo y validación de entrada | Fabiana | Preprocesado + modelo cargados; entrada validada con Pydantic |
| App Streamlit o cliente de demo | Fabiana | Interfaz que pide datos del paciente y devuelve la predicción |
| Tests de preprocesado y endpoint | Elena | pytest cubre preprocesado y `/predict` |

## Hito 5 · Informe, demo y cierre

| Tarea | Responsable | Criterios de aceptación |
| --- | --- | --- |
| Informe de rendimiento | Elena | Recall, precisión, F1 y AUC-ROC en test, matriz de confusión e importancias |
| README final, límites y demo | Fabiana | Instalación, uso, decisión del modelo, overfitting y límites |
| Prueba end-to-end y PR final | Elena | Clon limpio, API funcionando, tests y PR de entrega |

## Nivel medio y avanzado

| Tarea | Nivel | Responsable |
| --- | --- | --- |
| Búsqueda propia de hiperparámetros registrada en MLflow | Medio | Fabiana |
| Validación cruzada del baseline | Medio | Elena |
| Dockerizar la API | Avanzado | Elena |
| Guardar inputs y predicciones en base de datos | Avanzado | Fabiana |
| Despliegue en Render | Avanzado | Fabiana |

## Reglas de trabajo

- Ramas `feat/…`, `fix/…` y `docs/…` → PR a `dev` → PR final `dev` → `main`.
- Conventional commits en español.
- El test se mira una sola vez, después de elegir modelo y umbral con validación.
- Las métricas se calculan siempre con las mismas definiciones y se registran en MLflow.

## Entrega de Fabiana · 16/12/2026

- Datos y EDA (#3–#5): descarga validada, diccionario, nulos, gráficos e informe reproducible.
- Keras y sobreajuste (#9, #10): cinco configuraciones, EarlyStopping, curvas,
  arquitectura justificada y comparación train–test final en [GENERALIZACION.md](GENERALIZACION.md).
- MLflow y búsqueda (#13, #14, #23): siete runs, parámetros, métricas y artefactos pyfunc.
- Servicio y demo (#17, #18, #26): paquete validado, Pydantic, API, Streamlit y SQLite.
- Documentación (#21): instalación, reproducción, límites, resultados finales y demo.
- #27: [API pública en Render](https://ictus-fabi-elena-dj7o.onrender.com/docs) con el
  paquete de inferencia verificado por SHA-256. El [registro del despliegue](DEPLOY.md)
  recoge las pruebas sobre la URL pública.

## Estado de la entrega · 16/12/2026

**27 de 27 tareas verificadas.** Los cinco hitos y las ampliaciones de nivel
medio y avanzado están completos. La entrega en `main` incluye el [informe con
importancias](INFORME.md), la [validación cruzada](VALIDACION_CRUZADA.md),
Docker y la [demo](DEMO.md). Pasaron 67 pruebas en un clon limpio con Python
3.12.14. El servicio público usa la versión de la PR #46.

La evaluación final se realizó una vez sobre los dos modelos fijados en validación,
sin modificar selección ni umbrales. El plan quedó en el commit `1f41c55` antes de
inferir. El código reutiliza las métricas guardadas y bloquea reintentos incompletos.
