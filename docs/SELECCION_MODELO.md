# Regla de elección del modelo final (#15)

## Regla

El modelo se elige **solo con métricas de validación**. El test no participa en la
decisión y se evalúa una única vez al final.

1. Se descartan los modelos con **recall < 0,80**.
2. Si ninguno alcanza ese mínimo, se elige el de **mayor recall**.
3. Entre los candidatos, se elige el de **mayor precisión**.
4. Desempate: **F1** y después **AUC-ROC**.

## Por qué

- El problema clínico prioriza **no dejar pasar ictus**; por eso el primer filtro es el
  recall.
- La precisión evita elegir un modelo que avise de todo: entre modelos con recall
  suficiente, se prefiere el más preciso.
- F1 y AUC-ROC desempatan sin volver a mirar el test.
- Fijar la regla **antes** de ver el test evita ajustar la decisión a los resultados
  finales.

## Implementación

`src/selection.py` contiene:

- `rank_models(results)`: ordena los modelos según la regla.
- `select_model(results)`: devuelve el elegido, el motivo y la tabla.
- CLI: `python -m src.selection --results <fichero.json>`.

Formato de entrada:

```json
{
  "baseline": {"recall": 0.0, "precision": 0.0, "f1": 0.0, "roc_auc": 0.841, "umbral": 0.5},
  "balanceado": {"recall": 0.82, "precision": 0.151, "f1": 0.255, "roc_auc": 0.837, "umbral": 0.52},
  "keras": {"recall": 0.0, "precision": 0.0, "f1": 0.0, "roc_auc": 0.0, "umbral": 0.5}
}
```

```bash
python -m src.selection --results resultados_validacion.json
```

## Aplicación actual

Sobre los resultados de validación de #11:

| Posición | Modelo | Recall | Precisión | F1 | AUC-ROC | Umbral |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Balanceado + umbral recall ≥ 0,80 | 0,820 | 0,151 | 0,255 | 0,837 | 0,52 |
| 2 | Balanceado @0,5 | 0,820 | 0,146 | 0,248 | 0,837 | 0,50 |
| 3 | Balanceado + umbral F1 | 0,760 | 0,158 | 0,261 | 0,837 | 0,58 |
| 4 | Sin tratar @0,5 | 0,000 | 0,000 | 0,000 | 0,841 | 0,50 |

El candidato actual es **regresión logística balanceada con umbral 0,52**.

## MLflow y Keras

Cuando estén registrados los experimentos de MLflow (#13–#14) y los resultados de la
red Keras (#9–#12), se exportarán sus métricas de validación al mismo formato y se
aplicará esta regla. El test del modelo elegido se evaluará después, una sola vez, y
se documentará en el informe final.
