# Generalización final · tarea #10

Evaluación realizada el **2026-12-15T10:11:44.061555+00:00**. Plan fijado antes de inferir: `2bf0aee42d6d657d6e241a642c2fedbcb4921d0ea8340b62698736e9e9bcdd9c`.

Modelo elegido en validación: **logistic_balanced**. Mejor red fijada: **keras_64_32_dropout**.
Ambos modelos y sus umbrales se fijaron antes de consultar el test y se evaluaron en una única ejecución. El test sirve para informar rendimiento y brecha de generalización; no modifica la elección, los pesos ni los umbrales.

Dataset SHA-256: `644d473b05d2797006bd94865e4f8bb057f0c721617911613c82c8fcfc707420`. Split estratificado 60/20/20, semilla 42.

| Modelo | Conjunto | N | Positivos | Recall | Precisión | F1 | AUC-ROC | Accuracy | Umbral |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_balanced | train | 3066 | 149 | 0.792 | 0.138 | 0.236 | 0.849 | 0.750 | 0.52 |
| logistic_balanced | validation | 1022 | 50 | 0.820 | 0.151 | 0.255 | 0.837 | 0.765 | 0.52 |
| logistic_balanced | test | 1022 | 50 | 0.800 | 0.148 | 0.250 | 0.843 | 0.765 | 0.52 |
| keras_64_32_dropout | train | 3066 | 149 | 0.812 | 0.148 | 0.250 | 0.865 | 0.763 | 0.57 |
| keras_64_32_dropout | validation | 1022 | 50 | 0.820 | 0.150 | 0.253 | 0.838 | 0.763 | 0.57 |
| keras_64_32_dropout | test | 1022 | 50 | 0.780 | 0.147 | 0.247 | 0.841 | 0.767 | 0.57 |

## Diferencia train–test

Valores en puntos porcentuales, calculados como train menos test. La alerta del proyecto se activa cuando el valor absoluto supera 5 puntos; no es una prueba estadística de sobreajuste.

| Modelo | Recall | Precisión | F1 | AUC-ROC | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| logistic_balanced | -0.81 | -0.97 | -1.42 | +0.53 | -1.47 |
| keras_64_32_dropout | +3.21 | +0.09 | +0.29 | +2.39 | -0.42 |

La red Keras presenta una brecha de **+3.21 puntos de recall** y **+2.39 puntos de AUC-ROC**.
Ninguna de las cinco métricas supera la alerta absoluta de 5 puntos. Esto no demuestra ausencia de sobreajuste: el número de positivos es pequeño y la selección reutilizó validación.

Un valor positivo indica peor métrica en test; un valor negativo indica mejor métrica en test. Las diferencias entre modelos en test no se usan para elegir un nuevo ganador. La precisión sigue siendo limitada y la salida no está calibrada como riesgo clínico futuro.

## Matrices de confusión de test

Filas: clase real 0/1. Columnas: predicción 0/1; formato `[[TN, FP], [FN, TP]]`.

- **logistic_balanced**: `[[742, 230], [10, 40]]`.

- **keras_64_32_dropout**: `[[745, 227], [11, 39]]`.

## Registro y reutilización

[final_evaluation.json](final_evaluation.json) conserva únicamente métricas agregadas y el plan con hashes. Los experimentos de validación originales permanecen como registro histórico anterior a esta evaluación.

```bash
python -m src.final_evaluation
```

Si el JSON ya existe, el comando reutiliza los resultados y regenera este informe **sin volver a inferir sobre test**. Un bloqueo creado antes de la inferencia impide reintentar silenciosamente una ejecución incompleta. No borrar el registro para ajustar decisiones después de ver test.

La tarea #10 queda respaldada por estas métricas, las curvas y EarlyStopping ya registrados. Elena puede reutilizar los resultados para #20; siguen pendientes sus importancias y el informe final conjunto.
