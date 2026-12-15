# Validación cruzada del baseline (#24)

## Diseño

- **StratifiedKFold de 5 folds**, con mezcla y semilla 42, sobre el **split de
  entrenamiento**: 3.066 filas con 149 positivos.
- El preprocesado (imputación, escalado y one-hot) se ajusta **dentro de cada fold**,
  solo con sus cuatro quintas partes de entrenamiento.
- Se evalúan los dos modelos logísticos:
  - `logistic_baseline`: sin tratar el desbalance, umbral 0,50.
  - `logistic_balanced`: `class_weight="balanced"`, umbral 0,52.
- Los umbrales son los fijados en validación para el modelo final; no se vuelven a
  ajustar con los folds.
- La validación simple (1.022 filas) se mantiene aparte para comparar; **el test no se
  usa** en esta tarea.

## Métricas por fold · `logistic_balanced`

| Fold | N | Positivos | Recall | Precisión | F1 | AUC-ROC | Accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 614 | 30 | 0,567 | 0,106 | 0,179 | 0,773 | 0,746 |
| 2 | 613 | 29 | 0,759 | 0,133 | 0,227 | 0,858 | 0,755 |
| 3 | 613 | 30 | 0,833 | 0,134 | 0,230 | 0,847 | 0,728 |
| 4 | 613 | 30 | 0,800 | 0,151 | 0,254 | 0,851 | 0,770 |
| 5 | 613 | 30 | 0,867 | 0,154 | 0,261 | 0,861 | 0,760 |
| **Media ± desv.** | | | **0,765 ± 0,118** | **0,136 ± 0,019** | **0,230 ± 0,032** | **0,838 ± 0,037** | **0,752 ± 0,016** |

Rango de recall entre folds: 0,567–0,867. La variabilidad es apreciable porque cada
fold solo tiene ~30 positivos.

## Métricas por fold · `logistic_baseline`

| Fold | N | Positivos | Recall | Precisión | F1 | AUC-ROC | Accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 614 | 30 | 0,000 | 0,000 | 0,000 | 0,778 | 0,951 |
| 2 | 613 | 29 | 0,000 | 0,000 | 0,000 | 0,856 | 0,953 |
| 3 | 613 | 30 | 0,000 | 0,000 | 0,000 | 0,851 | 0,951 |
| 4 | 613 | 30 | 0,000 | 0,000 | 0,000 | 0,852 | 0,951 |
| 5 | 613 | 30 | 0,000 | 0,000 | 0,000 | 0,861 | 0,951 |
| **Media ± desv.** | | | **0,000 ± 0,000** | **0,000 ± 0,000** | **0,000 ± 0,000** | **0,840 ± 0,035** | **0,951 ± 0,001** |

Los cinco folds reproducen la trampa del desbalance: todo negativo, accuracy ~95 % y
recall 0. El AUC (~0,84) demuestra que las probabilidades sí ordenan bien.

## Comparación con el split simple

| Modelo | Métrica | Validación simple | CV 5 folds (media ± desv.) |
| --- | --- | ---: | ---: |
| `logistic_baseline` | Recall | 0,000 | 0,000 ± 0,000 |
| | Precisión | 0,000 | 0,000 ± 0,000 |
| | F1 | 0,000 | 0,000 ± 0,000 |
| | AUC-ROC | 0,841 | 0,840 ± 0,035 |
| | Accuracy | 0,951 | 0,951 ± 0,001 |
| `logistic_balanced` | Recall | 0,820 | 0,765 ± 0,118 |
| | Precisión | 0,151 | 0,136 ± 0,019 |
| | F1 | 0,255 | 0,230 ± 0,032 |
| | AUC-ROC | 0,837 | 0,838 ± 0,037 |
| | Accuracy | 0,765 | 0,752 ± 0,016 |

## Lectura

- El **AUC** es prácticamente idéntico entre la validación simple y la media de los
  folds (0,837 frente a 0,838 en el balanceado; 0,841 frente a 0,840 en el sin tratar).
  El modelo ordena igual de bien fuera de la partición concreta.
- El **recall y el F1 medios** del balanceado son algo menores que en validación
  (0,765 frente a 0,820; 0,230 frente a 0,255). La validación simple es algo optimista
  porque el **umbral se eligió en ella**; la validación cruzada es más honesta sobre la
  variabilidad esperable.
- La dispersión entre folds (std de recall 0,118) refleja que hay pocos positivos por
  fold (~30). No se debe leer como un modelo inestable, sino como la incertidumbre de
  una muestra pequeña.
- El baseline sin tratar confirma en los cinco folds que el umbral 0,5 es inútil para
  cribado pese a su accuracy del 95 %.

## Límites

- El umbral se mantiene fijo (0,50 / 0,52) desde validación; no es una validación
  cruzada anidada que vuelva a elegir el umbral en cada fold.
- La CV se hace solo sobre entrenamiento; validación se usa para comparar y **test no
  se toca**.
- Los resultados completos, con matrices de confusión por fold, están en
  [cross_validation.json](cross_validation.json).

## Reproducción

```bash
python -m src.cross_validation
```

Genera `docs/cross_validation.json` y verifica el hash del dataset frente a
`docs/experiments.json`. Pruebas: `tests/test_cross_validation.py`.
