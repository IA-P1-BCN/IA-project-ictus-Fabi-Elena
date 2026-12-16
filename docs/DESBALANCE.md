# Tratamiento del desbalance (#11)

## Estrategias comparadas

Comparamos las estrategias en **validación**. El test se reservó para la [evaluación final](GENERALIZACION.md).

1. **Sin tratar:** regresión logística con `class_weight=None` y umbral 0,5.
2. **Balanceado:** `class_weight="balanced"`, umbral 0,5.
3. **Balanceado + umbral F1:** se elige el umbral que maximiza F1.
4. **Balanceado + umbral recall ≥ 0,80:** entre los umbrales que alcanzan al menos
   0,80 de recall, se elige el de mayor precisión.

## Resultados en validación

| Estrategia | Recall | Precisión | F1 | AUC-ROC | Accuracy | Umbral |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sin tratar | 0,000 | 0,000 | 0,000 | 0,841 | 0,951 | 0,50 |
| Balanceado | 0,820 | 0,146 | 0,248 | 0,837 | 0,756 | 0,50 |
| Balanceado + umbral F1 | 0,760 | 0,158 | 0,261 | 0,837 | 0,790 | 0,58 |
| **Balanceado + recall ≥ 0,80** | **0,820** | **0,151** | **0,255** | **0,837** | **0,765** | **0,52** |

## Estrategia elegida

**`class_weight="balanced"` + umbral 0,52.**

Justificación:

- El problema clínico prioriza **detectar ictus**: el recall pasa de 0,000 a **0,820**
  (41 de los 50 positivos de validación).
- Entre los umbrales que logran al menos 0,80 de recall, se elige el de **mayor
  precisión** (0,151). El umbral de máximo F1 baja el recall a 0,76 sin una mejora
  relevante de precisión.
- La precisión sigue siendo baja (~15 %): el modelo genera bastantes falsos positivos.
  El [informe final](INFORME.md) cuantifica este coste en la matriz de confusión.
- El umbral se elige **solo con validación**; el test no se usa para esta decisión.

## Artefactos

`python -m src.desbalance` guarda en `modelos/desbalance/`:

- `model.joblib` y `preprocessor.joblib` del modelo balanceado.
- `metrics.json` con la estrategia, el umbral elegido y las métricas.
- `comparison.json` con las cuatro estrategias.

Datos, modelos y artefactos están fuera de Git.

## Limitación

La precisión baja implica que muchas alertas serían falsos positivos. Para mejorar el
equilibrio harían falta más datos, mejores variables o una calibración específica; no
se debe interpretar como un sistema clínico listo para producción.
