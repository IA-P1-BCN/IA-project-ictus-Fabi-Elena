# Informe de rendimiento final (#20)

Síntesis del modelo seleccionado para la entrega. Reutiliza la **evaluación única en
test** registrada el 15/12/2026 en [final_evaluation.json](final_evaluation.json) y
[GENERALIZACION.md](GENERALIZACION.md), y añade las **importancias** calculadas en
[importance.json](importance.json). El test no se ha vuelto a evaluar.

- **Modelo seleccionado:** `logistic_balanced` (regresión logística con
  `class_weight="balanced"`).
- **Umbral:** 0,52, fijado en validación antes de ver test.
- **Plan previo:** SHA-256 `2bf0aee42d6d657d6e241a642c2fedbcb4921d0ea8340b62698736e9e9bcdd9c`,
  fijado antes de inferir; ver [final_evaluation_plan.json](final_evaluation_plan.json).
- **Dataset:** SHA-256 `644d473b05d2797006bd94865e4f8bb057f0c721617911613c82c8fcfc707420`.
- **Split:** 3.066 train / 1.022 validación / 1.022 test; 50 positivos en test.
- **Test evaluado una sola vez.** No se ha usado para elegir modelo, entrenar ni ajustar
  umbrales.

## Métricas del modelo seleccionado

| Conjunto | N | Positivos | Recall | Precisión | F1 | AUC-ROC | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 3.066 | 149 | 0,7919 | 0,1385 | 0,2358 | 0,8486 | 0,7505 |
| Validación | 1.022 | 50 | 0,8200 | 0,1507 | 0,2547 | 0,8373 | 0,7652 |
| **Test** | **1.022** | **50** | **0,8000** | **0,1481** | **0,2500** | **0,8433** | **0,7652** |

Matriz de confusión en test (clase positiva = ictus, filas = real, columnas =
predicho):

|  | Predicho 0 | Predicho 1 |
| --- | ---: | ---: |
| **Real 0** | 742 | 230 |
| **Real 1** | 10 | 40 |

- **Recall 0,8000:** se detectan 40 de los 50 ictus del test.
- **Precisión 0,1481:** de 270 alertas positivas, 40 son ictus y 230 son falsos
  positivos.
- **F1 0,2500** y **AUC-ROC 0,8433**. La accuracy (0,7652) no debe leerse sola: el
  objetivo era priorizar recall, a costa de falsos positivos.

## Diferencia train–test

Valores en puntos porcentuales (train − test). El proyecto marca una alerta si el valor
absoluto supera 5 puntos.

| Modelo | Recall | Precisión | F1 | AUC-ROC | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| `logistic_balanced` | −0,81 | −0,97 | −1,42 | +0,53 | −1,47 |
| `keras_64_32_dropout` | +3,21 | +0,09 | +0,29 | +2,39 | −0,42 |

Ninguna métrica supera los 5 puntos. En el modelo seleccionado, el test va ligeramente
mejor que train en recall y solo pierde 0,53 puntos de AUC. La red Keras pierde 3,21
puntos de recall y 2,39 de AUC, también dentro del límite. Esto no demuestra ausencia
de sobreajuste: hay pocos positivos y el modelo/umbral se eligió con validación. Las
diferencias en test no se usan para cambiar el modelo.

## Comparación con la red Keras en test

Ambos modelos se fijaron antes de la evaluación y se midieron en la misma ejecución
única del plan; el test no cambia la selección.

| Modelo | Recall | Precisión | F1 | AUC-ROC | Accuracy | Umbral |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`logistic_balanced`** | **0,8000** | **0,1481** | **0,2500** | **0,8433** | 0,7652 | 0,52 |
| `keras_64_32_dropout` | 0,7800 | 0,1466 | 0,2468 | 0,8409 | 0,7671 | 0,57 |

La regresión logística balanceada mantiene el mejor recall y F1 en test, coherente con
la validación. La red Keras no muestra una ventaja que justifique cambiar la elección.
Matriz de confusión de Keras: `[[745, 227], [11, 39]]`.

## Variables con más peso

Importancia por **permutación sobre validación** para `logistic_balanced`: caída media
de AUC al barajar cada variable, 10 repeticiones. **No se usa el test** para esta
interpretación.

| Variable | Importancia AUC media | Desviación |
| --- | ---: | ---: |
| `age` | **0,3805** | 0,0264 |
| `hypertension` | 0,0076 | 0,0015 |
| `work_type` | 0,0073 | 0,0086 |
| `avg_glucose_level` | 0,0031 | 0,0045 |
| `ever_married` | 0,0024 | 0,0021 |
| `heart_disease` | 0,0003 | 0,0003 |
| `bmi` | −0,0001 | 0,0004 |
| `Residence_type` | −0,0003 | 0,0010 |
| `gender` | −0,0020 | 0,0019 |
| `smoking_status` | −0,0021 | 0,0047 |

Al permutar `age`, el AUC cae 0,3805 de media. La caída es mucho menor para el
resto de variables. Un valor negativo indica que el AUC aumentó al barajar esa
variable en esta muestra. Estas diferencias pequeñas pueden deberse al azar o a
la información que comparten varias variables. La importancia mide cuánto usa el
modelo cada variable y no permite inferir causalidad. Véase el [EDA](eda.md).

## Estabilidad en validación cruzada

La [validación cruzada 5-fold](VALIDACION_CRUZADA.md) sobre el split de entrenamiento
(3.066 filas) da para `logistic_balanced` un AUC medio de **0,838 ± 0,037** y un
recall medio de **0,765 ± 0,118**; el baseline sin tratar mantiene recall 0 y AUC
0,840 ± 0,035. El AUC medio es similar al de validación y test. El recall varía
entre 0,567 y 0,867 en los cinco folds, con 29 o 30 positivos por fold. El recall
de validación (0,820) puede ser optimista porque ahí se eligió el umbral.

## Límites

- Dataset histórico y pequeño; la salida **no es diagnóstico ni riesgo futuro**.
- Precisión baja: 230 falsos positivos y 10 falsos negativos en test. El umbral 0,52
  prioriza sensibilidad, pero generaría muchas alertas.
- El modelo no está calibrado clínicamente ni validado externamente.
- La evaluación en test se hizo una vez, con un plan fijado antes de consultarlo; no
  debe reutilizarse para ajustar modelo o umbral.

## Reproducción

Desde la raíz, con el entorno del README activado, el primer comando funciona sin
CSV. Para las importancias hay que descargar el dataset y generar los artefactos
de la regresión balanceada en `modelos/desbalance/`.

```bash
python -m src.final_evaluation   # reutiliza final_evaluation.json
python scripts/download_data.py  # si falta data/stroke.csv
python -m src.desbalance
python -m src.importance         # permutaciones en validación
```

- `python -m src.final_evaluation` solo regenera el informe si el JSON ya existe; un
  bloqueo impide repetir la inferencia de test.
- `python -m src.importance` verifica hash del dataset, split y métricas de validación
  antes de escribir `docs/importance.json`.
- Evaluación única y plan: [final_evaluation.json](final_evaluation.json),
  [final_evaluation_plan.json](final_evaluation_plan.json),
  [GENERALIZACION.md](GENERALIZACION.md).
- Comparación en validación: [COMPARACION.md](COMPARACION.md).
