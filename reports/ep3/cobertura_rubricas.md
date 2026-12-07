# Cruce de cobertura: EP3 y examen final transversal

Revisión de las dos pautas entregadas por Jason. Numeración de página
impresa, sin contar la portada. Se distingue evidencia técnica de acciones
que solo el equipo puede completar durante la entrega y defensa.

## EP3: los catorce indicadores de la rúbrica

| Indicador | Peso | Evidencia preparada | Responsable o cierre pendiente |
| --- | ---: | --- | --- |
| Pipeline modular completo | 3 % | `src/sign_mlp/`, scripts y notebook, etapas 1 a 9 del flujo | Gonzalo, Jenaro y Jason; notebook local ejecutado completo |
| Regularización y análisis de su efecto | 5 % | Informe 5–6, nueve configuraciones, curvas, Dropout, L2, BN, augmentation y callbacks | Jenaro; conservar también resultados negativos |
| Optimización controlada | 6 % | `plan_experimentos.csv`, `resultados_experimentos.csv`, selección por validación | Jenaro; no se ajustaron candidatos con test |
| Múltiples métricas y generalización | 3 % | Informe 7, accuracy, precisión, recall, F1, ROC-AUC OVR, brechas | Jason, dos candidatos evaluados |
| Auditoría de sesgos y mitigación | 5 % | Datos de Gonzalo, F1/soporte por letra y tabla hallazgo-medida-evidencia futura en 7.4 | Compartido; no afirmar equidad demográfica sin atributos |
| Implementación e interpretación XAI | 3 % | Grad-CAM CNN, LIME MLP, seis casos compartidos, R² y límites | Jason, informe 8 y `protocolo_xai.json` |
| Comparación MLP-CNN | 5 % | Tabla 9.1, métricas, curvas, parámetros, tiempos y XAI | Jason y Jenaro |
| Explicación del Pipeline | 8 % | Informe 3–4, guion y seis fases CRISP-DM | Defensa individual: todos deben poder explicarlo |
| Justificación de hiperparámetros | 10 % | F1 val y desempate por CE predictiva, separación de L2, costos y curvas | Jenaro; todos preparan preguntas cruzadas |
| Análisis de configuraciones | 11 % | Las nueve corridas, incluidas variantes que no mejoraron, tabla 6.2 | Jenaro, tablas y curvas conservadas |
| Interpretación, límites y mejoras | 8 % | Informe 7–10, debilidades por letra, scores altos erróneos y límites XAI | Jason y revisión grupal |
| Justificación integral del modelo final | 10 % | CNN-2 recomendada por calidad, brechas y clases débiles; costo y riesgos aceptados | Jason, `modelo_recomendado.json` |
| Evaluación crítica del Pipeline | 11 % | Informe 10 y cierre notebook: fortalezas, riesgos y mejoras viables | Compartido; no confundir validación interna con externa |
| Informe y presentación con evidencia | 12 % | Markdown integrado, notebook ejecutado, tablas/figuras, guion y cuatro diapositivas de Jason | Diez diapositivas integradas; faltan revisión y ensayo grupales |
| **Total** | **100 %** | | |

Referencia: EP3, páginas impresas 14–18. El nivel superior exige
interpretar y justificar la evidencia, no solo mostrar archivos.

## EFT: los seis criterios de la rúbrica

| Criterio | Peso | Evidencia integrada | Cierre |
| --- | ---: | --- | --- |
| Planteamiento integral del problema | 15 % | Informe 1: propósito educativo, dataset, 24 clases, alcance y variante 80/20 semilla 42 | Grupo conserva respaldo de la variante declarada ante el docente |
| Preparación y trazabilidad | 15 % | Auditoría, hashes CSV/splits, semilla, transformaciones, manifestos pre/post test | Datos de Gonzalo y trazabilidad final |
| Dos enfoques funcionales | 20 % | MLP y CNN, referencias reentrenadas y variantes mejoradas, pesos publicados | Jenaro; modelos recargados y verificados |
| Validación y análisis comparativo | 20 % | Métricas, matrices, curvas, soporte, errores y comparación final | Jason, con las curvas originales de Jenaro |
| Regularización y generalización | 15 % | Nueve experimentos controlados más evaluación de candidatos y límites | Compartido; no prometer mejora universal |
| Informe, presentación y defensa | 15 % | Markdown, notebook, demo de entrada a predicción, guion y trazabilidad | Diez diapositivas integradas; defensa y ensayo grupales pendientes |
| **Total** | **100 %** | | |

Referencia: EFT, páginas impresas 8–10.

## Requisitos fuera de las tablas que también deben mantenerse

- **EFT, variante propia:** el documento describe las 24 letras y partición
  estratificada propia; la pauta pide declararla antes de desarrollar EFT.
  La conversación confirma continuidad del dataset, pero no sustituye el
  respaldo del grupo sobre cuándo declaró su variante.
- **EFT, prototipo:** `scripts/demo_ep3.py` y sección 8 del notebook reciben
  una imagen, preprocesan y entregan una clase. Se incluyen un acierto y un
  error conocidos y carga de PNG/JPG. Los ejemplos no sustituyen las 7.172
  imágenes evaluadas.
- **EP3, Google Colab:** el notebook incorpora una primera celda de
  preparación que descarga la rama pública del proyecto. La ejecución registrada fue local.
  La sesión Colab ejecutó las 14 celdas sin errores. El registro
  `verificacion_colab.json` y el notebook descargado conservan la evidencia.
- **Ambas, reproducibilidad:** datos, modelos, código, requisitos y evidencias
  se incluyen en el paquete. `requirements-lock-jason.txt` registra el entorno
  local de evaluación. Entrenar de nuevo es una nueva corrida, no la misma
  evidencia de los checkpoints entregados.
- **Ambas, CRISP-DM:** seis fases en el informe y guion, incluida la demo
  controlada como prototipo de despliegue y sus límites.
- **Ambas, diez minutos y evaluación individual:** Jason dispone de 3:20
  incluida la demo. El grupo tiene que ensayar y todos preparar preguntas
  cruzadas; ese desempeño no se puede verificar ejecutando código.
- **EFT, trazabilidad de decisiones:** nueve configuraciones, criterio de
  selección, época de pesos, hashes y cambios de Jason quedan identificados.
- **Formato:** informe Markdown, notebook Python documentado, datos y
  carpetas `data/`, `models/`, `images/`, `reports/` y `README.md`.

## Comprobaciones realizadas

- Se verificaron los dos checkpoints originales y ambos CSV por SHA-256.
- Se reprodujo la partición de validación y el F1 macro de los pesos cargados.
- Se cotejaron las métricas con un cálculo independiente desde las matrices.
- El notebook completo ejecutó sus 14 celdas de código sin errores localmente.
- Pasaron doce pruebas, incluidas Grad-CAM, remapeo de clases, rechazo de
  checkpoints alterados, carga de imagen PNG y rutas HTTP de la demo.
- Se revisaron los mapas XAI y se documentó la baja fidelidad de LIME.

El estado de las figuras y diapositivas corresponde a los archivos finales
del paquete. La presentación grupal está integrada: 1–3 reconstruidas de la documentación,
4–6 de Jenaro y 7–10 de Jason. La comprobación remota en Colab está completada.
El ensayo, la defensa y la revisión final del equipo siguen pendientes;
la pauta `presentation/ENSAYO_GRUPAL_EP3_EFT.md` prepara ese trabajo humano.
