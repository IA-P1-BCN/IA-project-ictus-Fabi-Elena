# Paquete de inferencia fijado

`model-bundle.zip` (3.350 bytes) contiene únicamente `config.json`,
`preprocessor.joblib` y `model.joblib` de `logistic_balanced`, umbral 0,52.
Se generó en el lote `20261210T135246Z` y la selección se confirmó en el PR #35,
antes de consultar test. Los hashes coinciden con `docs/final_evaluation_plan.json`.

SHA-256: `b7019bb3ef70768bda842488c73b9e33f29f6061e1d3f1bb644cafe7e7282c73`.

Este pequeño artefacto se versiona expresamente para que Render lo reciba al clonar
el repositorio privado, sin una credencial adicional para descargar una release.
También se conserva en la [release model-v0.1.0](https://github.com/IA-P1-BCN/IA-project-ictus-Fabi-Elena/releases/tag/model-v0.1.0).
El CSV, los demás modelos, MLflow y las predicciones locales siguen ignorados.

No reemplazarlo entrenando o ajustando decisiones después de ver test. El instalador
comprueba el SHA-256 del ZIP y los hashes internos antes de cargar el paquete propio.
Configuración y verificación del servicio: [DEPLOY.md](../docs/DEPLOY.md).
