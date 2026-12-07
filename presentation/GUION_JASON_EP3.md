# Guion de Jason: EP3 y examen transversal

Tiempo total: 06:40 a 10:00, **3 minutos 20 segundos**, incluida la demo.
Las transiciones anteriores del grupo conservan sus diez segundos asignados.

## Diapositiva 7: evaluación (06:40–07:30, 50 s)

Evaluamos los dos modelos que Jenaro eligió con validación, sin volver a
entrenarlos. Comprobamos que fueran los mismos archivos y usamos las
7.172 imágenes del test oficial. La CNN logró 98,84 por ciento de aciertos
y F1 macro 0,9893. La MLP obtuvo 81,30 por ciento y 0,7940.
F1 macro da el mismo peso a cada letra. La CNN acertó 7.089 imágenes y
cometió 83 errores. En la matriz, las filas son las letras reales y las
columnas las predichas. Aunque ambas redes tenían validación perfecta,
la brecha con test fue 1,16 puntos en CNN y 18,70 en MLP.

## Diapositiva 8: errores y explicabilidad (07:30–08:25, 55 s)

Los errores CNN se concentran en G con H, T con X y N con M: las cuatro
confusiones principales suman 79 de los 83 errores. Explicamos las mismas
seis imágenes con Grad-CAM en CNN y LIME en MLP. En la G correcta,
Grad-CAM resalta zonas cercanas a dedos y contornos. En la G que la CNN
confunde con H también aparecen regiones periféricas. El mapa ayuda a
inspeccionar la decisión, pero no demuestra su causa. LIME tuvo una
fidelidad local baja, con R cuadrado entre 0,17 y 0,41. Por eso registramos
esa limitación y no presentamos sus colores como una explicación precisa.

## Diapositiva 9: recomendación (08:25–09:10, 45 s)

Recomendamos CNN dos por su mayor F1, menor brecha y mejor resultado
en la clase más débil. Tiene unos 244 mil parámetros frente a 573 mil
de la MLP. Aceptamos un costo: entrenó en 325 segundos frente a 45,
medidos en el mismo entorno de Jenaro. Menos parámetros no significa
entrenar más rápido. La recomendación considera métricas, errores,
costo y explicabilidad. No podemos medir equidad entre personas porque
el dataset no tiene atributos demográficos, y todavía falta una prueba externa.

## Diapositiva 10 y demo: funcionamiento y cierre (09:10–10:00, 50 s)

**09:10–09:15:** cambiar a la demo ya abierta, sin iniciar el servidor en vivo.

**09:15–09:35:** pulsar «Acierto: G», después «Error: G como H».

El prototipo recibe una imagen, la convierte a gris y a 28 por 28 y entrega
la letra. Aquí acierta G; en esta otra imagen predice H aunque la real es G.
Son ejemplos elegidos para mostrar funcionamiento y límites. La evaluación
completa fue sobre las 7.172 imágenes, no solo sobre estos casos.

**09:35–10:00:** volver a la diapositiva de cierre.

El sistema también permite cargar una imagen. Los scores no garantizan
aciertos y el rendimiento con fotos externas todavía no está validado.
La CNN es nuestra recomendación para este prototipo de letras estáticas ASL.
J y Z requieren movimiento. El siguiente paso es evaluar personas,
fondos e iluminación nuevos, con consentimiento y monitoreo.

## Preparación de la demo

Antes de exponer, ejecutar `python scripts/demo_ep3.py`, abrir
http://127.0.0.1:8765 y comprobar ambos botones. Mantener notebook y
demo abiertos. Si el navegador falla, ejecutar en el notebook la sección
8, que muestra las mismas entradas, etiquetas reales y predicciones.
No presentar un pantallazo como si fuera una inferencia en vivo.

## Preguntas que debes poder responder

**¿Por qué no usaron solo accuracy?** Porque puede ocultar letras difíciles.
F1 macro da igual peso a cada letra y se complementa con soporte y matriz.

**¿Por qué validación perfecta y test menor?** El split interno y el test
oficial tienen composiciones y condiciones diferentes. La auditoría no
encontró duplicados exactos, pero no demuestra independencia por persona
ni ausencia de similitud visual. La generalización exige más evidencia.

**¿Eligieron los hiperparámetros mirando test?** No. Jenaro seleccionó
MLP-3 y CNN-2 con validación. Jason comparó después esos dos candidatos
congelados para recomendar el del prototipo, sin nuevos ajustes.

**¿El test es completamente nuevo para el grupo?** No. Ya se usó en EP1
y EP2. La evaluación actual es una comparación interna; falta un set externo.

**¿Por qué Batch Normalization?** Empató en F1 de validación con las bases
y ganó el desempate por menor crossentropy predictiva. Eso no garantizaba
mejor test. BN usa estadísticas guardadas durante inferencia.

**¿EarlyStopping detuvo las corridas?** No. Las nueve llegaron a veinte
épocas. Restauró los mejores pesos: época veinte MLP y dieciocho CNN.

**¿Qué hace Grad-CAM?** Pondera activaciones convolucionales según sus
gradientes para una puntuación de clase. Aquí explica el logit, con un
mapa 7x7 ampliado. No prueba causalidad ni confianza.

**¿Por qué LIME no es concluyente?** Su sustituto lineal aproxima mal al
MLP en estos casos. Los bloques negros pueden salir del dominio. Mostramos
R² y la diferencia entre la predicción del sustituto y la red.

**¿Por qué mostrar un error en la demo?** Para evidenciar que el prototipo
funciona y tiene límites. No escogemos solo aciertos para aparentar perfección.

**¿Más score significa que siempre acierta?** No. Ocho errores CNN tienen
score al menos 0,9; la MLP se equivoca en #58 con score 0,9915. Calibrar
y fijar abstención necesita validación separada.

**¿Cómo saben qué letra corresponde a la salida?** Usamos el orden de
clases guardado. La salida nueve es K, porque J no está en el dataset.

**¿Por qué el AUC MLP es alto si su accuracy es menor?** El AUC evalúa el
orden de probabilidades por clase contra las demás; accuracy usa el argmax.
Miden aspectos distintos. F1 y los errores muestran el problema de clasificación.

**¿Esto traduce lenguaje de señas?** Reconoce una de 24 letras estáticas ASL.
No reconoce palabras, contexto, movimiento ni todas las lenguas de señas.

**¿Qué sigue?** Datos externos consentidos, separación por persona,
evaluación de clases difíciles, calibración con validación y monitoreo.
