# Procedencia de las evidencias publicadas

Los archivos de evaluación y XAI derivan exclusivamente de los dos CSV de
Sign Language MNIST y de los checkpoints que ya estaban publicados en esta
rama del repositorio. No se incorporaron fotos de alumnos, pacientes ni
usuarios externos ni archivos de una cuenta privada de Drive.

| Entrada pública preexistente | SHA-256 |
| --- | --- |
| `data/raw/sign_mnist_train.csv` | `4c2897f19fab2b0ae2a7e4fa82e969043315d9f3a1a9cc0948b576bf1189a7e5` |
| `data/raw/sign_mnist_test.csv` | `0e9d67bae23e67f40728e0b63bf15ad4bd5175947b8a9fac5dd9f17ce133c47b` |
| `models/ep3/mlp_selected.keras` | `f1571ff8d2027a8ca67da55475913ec8329415e6f4aafdef36e6734efc0a17d9` |
| `models/ep3/cnn_selected.keras` | `3916c8a09790b7632fb8ad1e53703263efc4e96efa6651c6b324146039473368` |

Estos cuatro archivos estaban disponibles en el commit público de origen
`29ad3fbb50b4f1e44955dfd655ff2317a7159825`.

- `predicciones_*.csv` contiene índice del test público, letra real, letra
  predicha, acierto y scores. No contiene nombres ni identificadores de personas.
- `predicciones_finales.npz` conserva etiquetas numéricas y probabilidades
  de ese mismo test y de la validación obtenida del CSV público de entrenamiento.
- `mapas_xai.npz`, `casos_xai.csv` e imágenes XAI se generan para seis filas
  de ese test público, identificadas por sus índices 0, 168, 9, 58, 33 y 207.
- Las matrices y tablas son agregaciones de esas predicciones.
- La presentación usa figuras del mismo dataset y las curvas de experimentos
  ya publicados por el equipo.

Los PDFs de las pautas entregadas por el estudiante se excluyen de GitHub
y se mantienen únicamente en el paquete local. Tampoco se publican el
entorno virtual, credenciales, archivos de otros proyectos ni el ZIP local.
