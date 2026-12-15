# Informe de rendimiento · modelo seleccionado (#20)

Evaluación única en test del modelo elegido por la regla de validación. Fecha:
2026-12-15.

- **Modelo seleccionado:** `logistic_balanced` (regresión logística con
  `class_weight="balanced"`).
- **Artefacto:** `modelos/desbalance/` (`RegresionLogisticaBalanceada`), regenerado con
  el mismo split y semilla.
- **Umbral:** 0,52, elegido en validación.
- **Dataset:** SHA-256 `644d473b05d2797006bd94865e4f8bb057f0c721617911613c82c8fcfc707420`.
- **Split:** 3.066 train / 1.022 validación / 1.022 test; test con 50 positivos.
- **Test evaluado una sola vez.** No se ha usado para elegir modelo ni umbral.

## Métricas en test

| Conjunto | Recall | Precisión | F1 | AUC-ROC | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 0,7919 | 0,1385 | 0,2358 | 0,8486 | 0,7505 |
| Validación | 0,8200 | 0,1507 | 0,2547 | 0,8373 | 0,7652 |
| **Test** | **0,8000** | **0,1481** | **0,2500** | **0,8433** | **0,7652** |

Matriz de confusión en test (clase positiva = ictus):

|  | Predicho 0 | Predicho 1 |
| --- | ---: | ---: |
| **Real 0** | 742 | 230 |
| **Real 1** | 10 | 40 |

- **Recall 0,8000:** se detectan 40 de los 50 ictus del test.
- **Precisión 0,1481:** de 270 alertas positivas, 40 son ictus y 230 son falsos
  positivos.
- **F1 0,2500** y **AUC-ROC 0,8433**.
- La accuracy (0,7652) no debe leerse sola: el modelo está pensado para no dejar pasar
  ictus, a costa de generar falsos positivos.

## Diferencia train–test

| Métrica | Train | Test | Diferencia (puntos) |
| --- | ---: | ---: | ---: |
| Recall | 0,7919 | 0,8000 | −0,81 |
| Precisión | 0,1385 | 0,1481 | −0,97 |
| F1 | 0,2358 | 0,2500 | −1,42 |
| AUC-ROC | 0,8486 | 0,8433 | +0,53 |

Ninguna diferencia supera los 5 puntos. El recall en test es ligeramente superior al
de train (−0,81 puntos) y el AUC solo baja 0,53 puntos: no hay señal de alarma de
sobreajuste. Las cifras de validación son algo optimistas porque se reutilizaron para
elegir el modelo y el umbral; por eso la referencia final es test.

## Variables con más peso

Importancia por permutación sobre **validación** (caída media de AUC al barajar cada
variable; 10 repeticiones). No se usa el test para esta interpretación.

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

`age` domina claramente el rendimiento del modelo. Las importancias negativas o casi
nulas son ruido de la permutación (su desviación es mayor que la media): en esta
muestra el resto de variables aporta poco una vez fijada la edad. Esto es coherente con
el EDA de [docs/eda.md](eda.md).

## Comparación con Keras

La comparación se hizo **solo con validación** para no gastar el test: ver
[COMPARACION.md](COMPARACION.md). La mejor red (`keras_64_32_dropout`) empató en recall
(0,820) pero no mejoró precisión ni F1; por eso el modelo seleccionado fue la regresión
logística balanceada. Solo el modelo seleccionado se ha evaluado en test.

## Límites

- Dataset histórico y pequeño; la salida **no es diagnóstico ni riesgo futuro**.
- Precisión baja: 230 falsos positivos en test. El umbral 0,52 prioriza sensibilidad,
  pero genera muchas alertas.
- La evaluación en test se ha hecho una vez y no se ha usado para ajustar nada.
- El modelo no está calibrado clínicamente ni validado externamente.

## Reproducción

```bash
python -m src.test_report
```

- Si `docs/test_metrics.json` ya existe, el script **no vuelve a evaluar el test**:
  muestra los resultados guardados. Solo `--force` lo sobrescribe, y no debe usarse
  para ajustar el modelo tras ver test.
- El script comprueba el hash del dataset, los tamaños del split y que las métricas de
  validación coinciden con las guardadas y con `docs/experiments.json`.
- Resultados numéricos completos: [docs/test_metrics.json](test_metrics.json).
