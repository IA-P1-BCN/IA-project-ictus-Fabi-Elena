# Experimentos · Keras y MLflow

Lote `20261210T135246Z`; dataset SHA-256 `644d473b05d2797006bd94865e4f8bb057f0c721617911613c82c8fcfc707420`.

Dos baselines y cinco redes usan el mismo split estratificado 60/20/20 y semilla 42. Preprocesado y pesos de clase se ajustan solo en train. Esta búsqueda no utiliza el test.

La búsqueda propia modifica capas, Dropout y learning rate. Cada prueba registra parámetros, métricas homogéneas, curvas y un modelo MLflow pyfunc con preprocesado y umbral incluidos.

| Modelo | Recall | Precisión | F1 | AUC-ROC | Umbral |
| --- | ---: | ---: | ---: | ---: | ---: |
| logistic_baseline | 0.000 | 0.000 | 0.000 | 0.841 | 0.50 |
| logistic_balanced | 0.820 | 0.151 | 0.255 | 0.837 | 0.52 |
| keras_32_16 | 0.820 | 0.128 | 0.222 | 0.832 | 0.55 |
| keras_64_32 | 0.800 | 0.147 | 0.248 | 0.839 | 0.59 |
| keras_32 | 0.820 | 0.147 | 0.249 | 0.835 | 0.54 |
| keras_64_32_lr_low | 0.800 | 0.144 | 0.245 | 0.839 | 0.57 |
| keras_64_32_dropout | 0.820 | 0.150 | 0.253 | 0.838 | 0.57 |

Candidato según la regla existente: **logistic_balanced**. Mejor red: **keras_64_32_dropout**.

Se elige con métricas de validación, nunca con test. Se descartan los modelos con recall < 0.80; si ninguno lo alcanza, se elige el de mayor recall. Entre los candidatos, se elige el de mayor precisión; desempate por F1 y después por AUC-ROC. El test se evalúa una sola vez al final.

La arquitectura elegida usa capas densas ReLU, Dropout y salida sigmoide; Adam y entropía cruzada binaria. EarlyStopping observa val_loss con paciencia 10, min_delta 0,0001 y restaura los mejores pesos. Los pesos de clase de train se aplican también a la pérdida de validación para hacer comparables ambas curvas. Las métricas de clasificación son sin ponderar.

![Curvas de la mejor red](figures/keras_loss.png)

Configuración de la mejor red: capas **64,32**, Dropout **0.5**, learning rate **0.001** y batch **64**. Se selecciona por las métricas de validación, no por el número de capas. La diferencia de precisión respecto al baseline balanceado es pequeña y no demuestra superioridad estadística de ningún modelo.

## Sobreajuste

Mejor red: 25 épocas ejecutadas; mejores pesos de la época 15. Diferencia train–validación: recall **-0.79 puntos** y AUC-ROC **2.72 puntos**.

Una brecha superior a 5 puntos alerta sobre generalización. La selección de arquitectura y umbral reutiliza validación, así que estas métricas son optimistas; no son una estimación final independiente. La diferencia train–test de #10 se midió el 15/12, después de la [confirmación de #12](COMPARACION.md): +3,21 puntos de recall y +2,39 de AUC para la mejor red. Resultados e interpretación en [GENERALIZACION.md](GENERALIZACION.md). Este documento y `experiments.json` conservan el registro histórico de validación; el test posterior no cambia la selección.

## Reproducción y evidencias

```bash
python -m src.experiments --output modelos/replica/experiments --report modelos/replica/docs
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

El resumen agregado y los IDs originales están en [experiments.json](experiments.json).
El comando crea nuevos runs de MLflow y guarda la réplica en `modelos/replica/` para
conservar los informes originales y el paquete de la demo en `modelos/selected/`.

Fuentes técnicas: [EarlyStopping](https://keras.io/api/callbacks/early_stopping/) y [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/).

## Registro posterior de la evaluación final · 15/12/2026

Las métricas agregadas de `final_evaluation.json` se añadieron a los runs originales
de `logistic_balanced` (`5fcc2d4c5dec4f138cf53253d5322caf`) y
`keras_64_32_dropout` (`0c281e10c195494c9345c7102bfd2274`), con prefijos
`final_train_`, `final_test_` y `final_gap_points_`. Se guardaron plan, JSON e informe
en `final_evaluation/` y se verificó la lectura de las métricas desde MLflow.
No se reentrenó ni se repitió la inferencia para registrar estos resultados.
