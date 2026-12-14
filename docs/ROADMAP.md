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

## Entrega de Fabiana · 10/12/2026

- Datos y EDA (#3–#5): descarga validada, diccionario, nulos, gráficos e informe reproducible.
- Keras (#9): cinco configuraciones con Dropout, semillas y EarlyStopping.
- MLflow y búsqueda (#13, #14, #23): siete runs completos, parámetros, métricas,
  artefactos pyfunc y comparación en `docs/EXPERIMENTOS.md`.
- Servicio y demo (#17, #18, #26): carga de paquete, contrato Pydantic, API,
  Streamlit y persistencia SQLite con pruebas de integración.
- Documentación (#21): instalación, reproducción, límites y guion de demo.
- #10 queda en curso: curvas y control train–validación terminados; falta medir e
  interpretar train–test después de la selección final y junto al informe #20.
- #27 queda en curso: Blueprint y transferencia del paquete preparados; falta
  conectar Render, desplegar y verificar una URL pública.

## Revisión de seguimiento · 14/12/2026

Elena completó #12, #16 y #19 el 11/12. El PR #35 incorpora la comparación verificada
y cinco pruebas adicionales; la suite completa registrada en #19 es de **51 tests**.
La comparación confirma `logistic_balanced` y el umbral 0,52. El test sigue reservado.

El tablero tiene **21 Done, 2 In Progress y 4 Todo**. Fabiana mantiene **11 de sus
13 tareas cerradas**; solo #10 y #27 continúan abiertas:

| Tarea | Trabajo que falta | Dependencia actual |
| --- | --- | --- |
| #10 · Sobreajuste | Medir e interpretar train–test; curvas y arquitectura ya entregadas | Evaluación final con Elena en #20; #12 ya no está pendiente |
| #27 · Render | Conectar la cuenta, alojar el paquete, desplegar y verificar una URL | Acceso al servicio Render; ZIP y configuración ya preparados |

Las cuatro tareas Todo son de Elena: #20 (informe final), #22 (cierre y PR a main),
#24 (validación cruzada) y #25 (Docker). La revisión de estado no consume el test
reservado ni cambia la selección del modelo.
