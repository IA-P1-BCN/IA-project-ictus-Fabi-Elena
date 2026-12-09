# Baseline y protocolo de validación (#7, #8)

## Partición

Dataset real: **5.110 filas**, **249 positivos (4,87 %)**, **201 nulos en `bmi`**.

| Conjunto | Filas | Positivos |
| --- | ---: | ---: |
| Train | 3.066 | 149 |
| Validación | 1.022 | 50 |
| Test | 1.022 | 50 |

- Partición **estratificada** y reproducible (`random_state=42`).
- El **test queda reservado** y no se evalúa hasta la entrega final.
- El preprocesado se ajusta solo con train; validación y test solo se transforman.

## Modelos comparados

- **Dummy (siempre no):** `DummyClassifier(strategy="most_frequent")`. Predice siempre
  la clase mayoritaria; sirve para visualizar la trampa del desbalance.
- **Regresión logística:** `LogisticRegression(max_iter=1000, random_state=42)` con el
  preprocesado común (mediana + escalado, moda + one-hot).

## Resultados en validación (umbral 0,5)

| Modelo | Recall | Precisión | F1 | AUC-ROC | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dummy (siempre no) | 0,000 | 0,000 | 0,000 | 0,500 | 0,951 |
| Regresión logística | 0,000 | 0,000 | 0,000 | 0,841 | 0,951 |

Matriz de confusión de ambos modelos: `[[972, 0], [50, 0]]`.

## Lectura

- La **accuracy del 95,1 %** es exactamente la trampa del enunciado: no detecta ningún
  ictus.
- La regresión logística **ordena mejor las probabilidades** que el dummy (AUC 0,841
  frente a 0,500), pero el **umbral 0,5** no es adecuado para una clase tan minoritaria.
- La siguiente tarea (#11) trata el desbalance con `class_weight`, sobremuestreo o un
  umbral ajustado. El modelo y el umbral se elegirán con validación.

## Reproducción

```bash
python -m src.train
```

Genera en `modelos/baseline/`:

- `model.joblib`
- `preprocessor.joblib`
- `metrics.json` (regresión logística, con hash del dataset y tamaños de split)
- `comparison.json` (dummy y regresión logística)

Los artefactos y el CSV están ignorados por Git.

## Regla de selección

El modelo y el umbral se eligen con las métricas de **validación**, priorizando el
recall de la clase positiva sin hundir la precisión. El test se evalúa una sola vez,
al final, y no se usa para ajustar decisiones.
