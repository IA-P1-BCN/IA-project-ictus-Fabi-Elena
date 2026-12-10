# EDA · Stroke

Fuente: [Stroke Prediction Dataset, fedesoriano](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset).

Comprobado: **5,110 filas, 12 columnas y 249 positivos (4.87%)**.
SHA-256 del CSV: `644d473b05d2797006bd94865e4f8bb057f0c721617911613c82c8fcfc707420`.

Reproducción: `python scripts/download_data.py` y `python -m src.eda`. El CSV, caché y modelos están excluidos de Git.

Se inspeccionan forma, target y nulos globales para validar la descarga. Las relaciones y conclusiones de modelado se calculan **solo con entrenamiento**: split estratificado 60/20/20, semilla 42. Validación elige modelos y umbrales; test queda reservado.

## Diccionario y nulos

| Columna | Descripción | Nulos |
| --- | --- | ---: |
| `id` | Identificador; se excluye del modelo. | 0 |
| `gender` | Categoría de género registrada (Female, Male, Other). | 0 |
| `age` | Edad en años; incluye edades fraccionarias. | 0 |
| `hypertension` | Hipertensión registrada: 0/1. | 0 |
| `heart_disease` | Enfermedad cardiaca registrada: 0/1. | 0 |
| `ever_married` | Matrimonio registrado: Yes/No. | 0 |
| `work_type` | Private, Self-employed, Govt_job, children o Never_worked. | 0 |
| `Residence_type` | Residencia: Urban/Rural. | 0 |
| `avg_glucose_level` | Nivel medio de glucosa registrado. | 0 |
| `bmi` | Índice de masa corporal; tiene valores ausentes. | 201 |
| `smoking_status` | never smoked, formerly smoked, smokes o Unknown. | 0 |
| `stroke` | Target: 1 indica ictus registrado, 0 ausencia registrada. | 0 |

![Distribución del target](figures/eda_target.png)

![Valores ausentes](figures/eda_nulos.png)

## Relaciones en entrenamiento

| Variable | Mediana sin ictus | Mediana con ictus |
| --- | ---: | ---: |
| age | 43.00 | 70.00 |
| avg_glucose_level | 91.65 | 105.92 |
| bmi | 28.00 | 30.30 |

| Indicador | Valor | Registros de train | Proporción con ictus |
| --- | ---: | ---: | ---: |
| hypertension | 0 | 2772 | 4.04% |
| hypertension | 1 | 294 | 12.59% |
| heart_disease | 0 | 2898 | 4.21% |
| heart_disease | 1 | 168 | 16.07% |

![Relaciones en entrenamiento](figures/eda_relaciones.png)

## Decisiones

- La clase positiva es minoritaria: accuracy por sí sola resulta engañosa. Comparar con el dummy y priorizar recall, acompañándolo de precisión, F1 y AUC-ROC.
- Imputar IMC con la mediana aprendida en train. Escalar numéricas y codificar categorías con el preprocesador común; ajustar todos sus parámetros exclusivamente en train.
- Edad y glucosa presentan diferencias entre grupos en train. Hipertensión y enfermedad cardiaca son asociaciones exploratorias; no prueban causalidad ni rendimiento individual.
- Conservar `Unknown` como categoría de tabaquismo; no equivale a no fumar. `Other` y `Never_worked` tienen pocos ejemplos: evitar conclusiones fuertes sobre esos grupos.
- Excluir `id`. Los registros son históricos, no contienen seguimiento prospectivo y no permiten estimar riesgo futuro. No usar el prototipo para decisiones clínicas.
