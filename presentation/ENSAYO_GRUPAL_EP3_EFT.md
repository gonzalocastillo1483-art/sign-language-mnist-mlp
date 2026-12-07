# Ensayo grupal EP3 y examen transversal

Usar `archivos/Presentacion_Grupal_EP3_EFT_Integrada.pptx` y `guion_ep3.md`.
El objetivo es diez minutos con los tres expositores, incluidos cambios y demo.
Esta pauta prepara el ensayo; no registra que el equipo ya lo haya realizado.

## Distribución exacta del tiempo

| Reloj | Lámina | Responsable | Duración | Idea que debe quedar clara |
| --- | ---: | --- | ---: | --- |
| 00:00–00:55 | 1 | Gonzalo | 55 s | Problema, propósito, 24 clases y KPIs |
| 00:55–02:00 | 2 | Gonzalo | 65 s | Seis fases CRISP-DM y relación entre etapas |
| 02:00–03:15 | 3 | Gonzalo | 75 s | Datos, split, hashes y cambios de soporte |
| 03:15–03:20 | — | Cambio a Jenaro | 5 s | Mantener la presentación abierta |
| 03:20–04:20 | 4 | Jenaro | 60 s | Cada técnica es una hipótesis, no una mejora garantizada |
| 04:20–05:25 | 5 | Jenaro | 65 s | Nueve experimentos, ranking por validación y pérdida sin L2 |
| 05:25–06:35 | 6 | Jenaro | 70 s | MLP-3/CNN-2, costos y pesos congelados |
| 06:35–06:40 | — | Cambio a Jason | 5 s | Pasar de selección a evaluación final |
| 06:40–07:30 | 7 | Jason | 50 s | Métricas reales, matriz y brechas |
| 07:30–08:25 | 8 | Jason | 55 s | Confusiones, Grad-CAM y límites de LIME |
| 08:25–09:10 | 9 | Jason | 45 s | Recomendar CNN-2 con varios criterios y su costo |
| 09:10–10:00 | 10 y demo | Jason | 50 s | Mostrar un acierto, un error y cerrar con límites |
| **Total** | **10** | **Equipo** | **600 s** | |

La última parte incluye 5 s para cambiar al navegador, 20 s de demo y 25 s
para volver y cerrar. El tiempo es una meta; el ensayo oral real debe medirlo.

## Antes de iniciar

- Actualizar la rama y abrir la presentación integrada.
- Ejecutar `python scripts/demo_ep3.py` y abrir http://127.0.0.1:8765.
- Comprobar los botones «Acierto: G» y «Error: G como H» antes del ensayo.
- Mantener abierto el notebook como respaldo. No instalar bibliotecas en vivo.
- Designar a alguien para observar el reloj y registrar el tiempo real.

## Tres pasadas

1. **Comprensión:** cada integrante explica el flujo completo con sus palabras.
   Corregir conceptos antes de intentar hablar más rápido.
2. **Tiempo:** ejecutar las diez láminas sin interrupciones. Anotar inicio y fin
   reales por bloque. Recortar repeticiones si se superan los tiempos, conservando
   resultados, justificación, XAI, riesgos y demo.
3. **Defensa:** hacer preguntas cruzadas al azar y practicar respuestas breves.
   Después comprobar que informe, notebook y presentación coinciden.

## Preguntas cruzadas y respuesta esperada

| Pregunta | Puntos mínimos de la respuesta |
| --- | --- |
| ¿Qué resuelve el sistema? | Clasifica 24 letras estáticas ASL; propósito educativo controlado; no traduce palabras o movimiento |
| ¿Cuál es la variante? | Clases declaradas y split propio estratificado 80/20, semilla 42, conservando test oficial |
| ¿Por qué se divide por 255? | Llevar intensidades a 0–1; mismo preprocesamiento al entrenar e inferir |
| ¿Por qué validación y test separados? | Validación elige configuraciones; test evalúa los candidatos congelados |
| ¿Qué significa semilla 42? | Repetir decisiones aleatorias con el mismo procedimiento; 42 no tiene una ventaja especial |
| ¿Cómo compararon las variantes? | Un factor respecto de su base, mismas condiciones, nueve corridas y resultados negativos conservados |
| ¿Por qué comparar pérdida sin L2? | La pérdida total incluye penalización distinta; separar CE predictiva y regularización |
| ¿Por qué eligieron BN? | Empate en F1 de validación y menor CE predictiva; aceptar costo adicional |
| ¿EarlyStopping terminó antes? | No: todas completaron 20 épocas; restauró los mejores pesos |
| ¿Qué modelos llegan al test? | MLP-3, época 20, y CNN-2, época 18; hashes identifican los archivos |
| ¿Por qué F1 macro? | Promediar F1 por letra con el mismo peso; complementar accuracy y soporte |
| ¿Cómo leer la matriz? | Filas reales, columnas predichas; diagonal aciertos; cada dirección es un error distinto |
| ¿Qué errores predominan en CNN? | G como H 21, T como X 21, H como G 19 y N como M 18; 79 de 83 |
| ¿Qué explica Grad-CAM? | Logit de una clase; mapa 7x7 en relu_conv_3, ampliado; no prueba causalidad |
| ¿Por qué no confiar ciegamente en LIME? | R² local 0,17–0,41 y sustituto distinto de la red; perturbaciones negras fuera del dominio |
| ¿Por qué CNN-2? | F1 0,9893, accuracy 98,84 %, menor brecha y mejor clase débil; mayor tiempo de entrenamiento |
| ¿Menos parámetros significa más rápido? | No; CNN tiene menos parámetros y entrenó 325 s frente a 45 s |
| ¿Un score alto garantiza acierto? | No; ocho errores CNN tienen score ≥0,9; no se ajustó abstención con test |
| ¿Pueden afirmar equidad demográfica? | No: faltan atributos; diferencias por letra no equivalen a equidad por personas |
| ¿Es evidencia externa nueva? | No: el test oficial ya tuvo uso histórico en EP1/EP2; se necesita un set externo reservado |

## Registro que completa el equipo

| Pasada | Gonzalo (meta 3:15) | Jenaro (meta 3:15) | Jason (meta 3:20) | Total con cambios (meta 10:00) | Corrección acordada |
| --- | --- | --- | --- | --- | --- |
| Tiempo 1 | Por medir | Por medir | Por medir | Por medir | |
| Tiempo 2 | Por medir | Por medir | Por medir | Por medir | |

Antes de entregar, cada integrante debe confirmar que puede abrir la misma
versión, explicar los resultados y responder fuera de su bloque. La aprobación
del equipo y el dominio oral quedan pendientes hasta que ellos los realicen.
