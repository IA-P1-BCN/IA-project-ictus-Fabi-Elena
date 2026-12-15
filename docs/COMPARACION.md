# Comparación baseline vs red neuronal (#12)

## Condiciones de la comparación

- Mismo split estratificado 60/20/20 y semilla 42: **3.066 train / 1.022 validación /
  1.022 test**.
- **50 positivos** en validación; todos los modelos usan el mismo dataset
  (`644d473b…`).
- Preprocesado y pesos de clase ajustados solo con train.
- Las métricas son de **validación**. El snapshot de experimentos conserva
  `test_evaluated: false` porque se registró antes de consultar test. La evaluación
  final posterior está separada en [GENERALIZACION.md](GENERALIZACION.md).
- La selección aplica la regla de #15: recall ≥ 0,80; después mayor precisión; desempate
  por F1 y AUC-ROC.

Los resultados están en [experiments.json](experiments.json) y el detalle de los runs
en [EXPERIMENTOS.md](EXPERIMENTOS.md).

## Tabla comparativa

| Pos. | Modelo | Familia | Recall | Precisión | F1 | AUC-ROC | Umbral |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `logistic_balanced` | Regresión logística | 0,820 | **0,151** | 0,255 | 0,837 | 0,52 |
| 2 | `keras_64_32_dropout` | Keras | 0,820 | 0,150 | 0,253 | 0,838 | 0,57 |
| 3 | `keras_64_32` | Keras | 0,800 | 0,147 | 0,248 | 0,839 | 0,59 |
| 4 | `keras_32` | Keras | 0,820 | 0,147 | 0,249 | 0,835 | 0,54 |
| 5 | `keras_64_32_lr_low` | Keras | 0,800 | 0,144 | 0,245 | 0,839 | 0,57 |
| 6 | `keras_32_16` | Keras | 0,820 | 0,128 | 0,222 | 0,832 | 0,55 |
| 7 | `logistic_baseline` | Regresión logística | 0,000 | 0,000 | 0,000 | 0,841 | 0,50 |

## Análisis

### Baseline sin tratar

Tiene el AUC más alto (0,841), pero con umbral 0,5 predice todo negativo: recall 0,000.
No sirve para cribado; su accuracy del 95,1 % es la trampa del desbalance.

### Regresión logística balanceada

Con `class_weight="balanced"` y umbral 0,52 alcanza recall 0,820, precisión 0,151,
F1 0,255 y AUC 0,837. Es el modelo más simple de los que detectan ictus, se explica
por coeficientes y es rápido de entrenar y servir.

### Mejor red Keras

`keras_64_32_dropout` (capas 64/32, Dropout 0,5, lr 0,001, batch 64) consigue el mismo
recall (0,820) con precisión 0,150, F1 0,253 y AUC 0,838. La diferencia con la
logística balanceada es mínima y **no demuestra superioridad**: la precisión y el F1
son ligeramente inferiores, y el AUC solo mejora 0,0002.

### Resto de redes

Las otras cuatro configuraciones quedan por debajo en precisión o recall. Dos bajan a
recall 0,800 y ninguna supera la precisión de la logística balanceada.

## Ventajas y limitaciones

| Modelo | Ventajas | Limitaciones |
| --- | --- | --- |
| Regresión logística balanceada | Simple, rápida, interpretable, reproducible y fácil de servir; mejor precisión entre los modelos con recall ≥ 0,80 | Modelo lineal; precisión baja (~15 %); umbral elegido en validación |
| Mejor red Keras | Captura relaciones no lineales; AUC ligeramente superior; flexible para futuras mejoras | Más compleja de entrenar y servir; requiere TensorFlow; misma precisión baja; sin mejora clara frente a la logística |
| Baseline sin tratar | AUC alto; muy simple | Recall 0 con umbral 0,5; inútil para cribado |

## Sobreajuste

La mejor red ejecutó 25 épocas y restauró los pesos de la época 15. La diferencia
train–validación fue **−0,79 puntos de recall** y **2,72 puntos de AUC-ROC**, por
debajo del límite de 5 puntos. Es una señal correcta, aunque la selección de
arquitectura y umbral reutiliza validación y hace estas cifras optimistas.

## Conclusión

No hay evidencia de que la red neuronal supere a la regresión logística balanceada en
esta comparación. La regla de #15 elige **`logistic_balanced`** como candidato por una
diferencia mínima de precisión (0,1507 frente a 0,1496); la mejor red queda como
alternativa si se amplían datos o se ajusta más. La precisión sigue siendo baja y el
test no intervino en esta selección. La evaluación final del 15/12, registrada en
[GENERALIZACION.md](GENERALIZACION.md), completa #10 y aporta métricas a #20; las
importancias y la síntesis del informe final están en [INFORME.md](INFORME.md).
