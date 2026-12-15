# Roadmap · Ictus con redes neuronales y MLOps

Plan por hitos del enunciado. El nivel esencial es la entrega; los niveles medio y
avanzado se abordan después. Cada tarea tiene criterios de aceptación en el GitHub
Project y una persona responsable.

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
| Optuna/KerasTuner registrado en MLflow | Medio | Fabiana |
| Validación cruzada del baseline | Medio | Elena |
| Dockerizar la API | Avanzado | Elena |
| Guardar inputs y predicciones en base de datos | Avanzado | Fabiana |
| Despliegue en Render | Avanzado | Fabiana |

## Reglas de trabajo

- Ramas `feat/…`, `fix/…` y `docs/…` → PR a `dev` → PR final `dev` → `main`.
- Conventional commits en español.
- El test se mira una sola vez, después de elegir modelo y umbral con validación.
- Las métricas se calculan siempre con las mismas definiciones y se registran en MLflow.

## Entrega de Fabiana · 15/12/2026

- Datos y EDA (#3–#5): descarga validada, diccionario, nulos, gráficos e informe reproducible.
- Keras y sobreajuste (#9, #10): cinco configuraciones, EarlyStopping, curvas,
  arquitectura justificada y comparación train–test final en [GENERALIZACION.md](GENERALIZACION.md).
- MLflow y búsqueda (#13, #14, #23): siete runs, parámetros, métricas y artefactos pyfunc.
- Servicio y demo (#17, #18, #26): paquete validado, Pydantic, API, Streamlit y SQLite.
- Documentación (#21): instalación, reproducción, límites, resultados finales y demo.
- #27: modelo publicado en release y paquete de 3,35 KB incluido en `deploy/` con
  SHA-256. Blueprint preparado para el repo privado. Falta conectar Render y
  verificar los endpoints públicos; no se declara desplegado.

## Estado del tablero · 15/12/2026

**26 Done, 1 In Progress y 0 Todo**. Fabiana: **12 de 13 tareas completadas**;
única pendiente #27 (Render). La conexión no está disponible en esta sesión y el
acceso al navegador tampoco funciona.

Elena completó #12, #16, #19, #20, #22, #24 y #25. Todas sus tareas están cerradas. El
informe final e importancias están en [INFORME.md](INFORME.md); la validación cruzada
está en [VALIDACION_CRUZADA.md](VALIDACION_CRUZADA.md); la API dockerizada está en
`Dockerfile`; la entrega final se integró en `main` mediante la PR #40, verificada en
un clon limpio con Python 3.12 (59 tests, API y demo) sin volver a evaluar test.

La evaluación final se realizó una vez sobre los dos modelos fijados en validación,
sin modificar selección ni umbrales. El plan quedó en el commit `1f41c55` antes de
inferir. El código reutiliza las métricas guardadas y bloquea reintentos incompletos.
