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

## Aplicación inicial (#11)

Sobre los resultados de validación de #11:

| Posición | Modelo | Recall | Precisión | F1 | AUC-ROC | Umbral |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Balanceado + umbral recall ≥ 0,80 | 0,820 | 0,151 | 0,255 | 0,837 | 0,52 |
| 2 | Balanceado @0,5 | 0,820 | 0,146 | 0,248 | 0,837 | 0,50 |
| 3 | Balanceado + umbral F1 | 0,760 | 0,158 | 0,261 | 0,837 | 0,58 |
| 4 | Sin tratar @0,5 | 0,000 | 0,000 | 0,000 | 0,841 | 0,50 |

El candidato actual es **regresión logística balanceada con umbral 0,52**.

## Aplicación a MLflow y Keras

`python -m src.experiments` aplica esta misma regla a siete runs: dos regresiones
logísticas y cinco configuraciones Keras. En el lote documentado en
[EXPERIMENTOS.md](EXPERIMENTOS.md), el candidato sigue siendo `logistic_balanced`
(recall 0,820, precisión 0,151 y umbral 0,52). La mejor red es
`keras_64_32_dropout` (recall 0,820, precisión 0,150 y umbral 0,57).

El paquete candidato se copia a `modelos/selected/` para API y demo. Elena revisó
la comparación y confirmó la selección en el [PR #35](https://github.com/IA-P1-BCN/IA-project-ictus-Fabi-Elena/pull/35)
del 11/12/2026; #12 está cerrada. El 15/12 se fijaron los hashes, modelos y umbrales
en [final_evaluation_plan.json](final_evaluation_plan.json), antes de la evaluación
única registrada en [GENERALIZACION.md](GENERALIZACION.md). #10 queda completada.
La selección permanece igual; #20 reutiliza estos resultados en el
[informe final](INFORME.md) y las importancias. No se volverá a ajustar modelo o umbral
mirando el test.
