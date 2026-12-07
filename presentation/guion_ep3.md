# Guion EP3 y EFT - 10 minutos

Las diapositivas 4 a 6 usan los resultados de las nueve corridas ya publicadas.
Las diapositivas 7 a 10 usan la evaluación final y reservan tiempo para la demo.
Las diez láminas están integradas. La revisión y el ensayo cronometrado son grupales.

## Gonzalo Castillo - diapositivas 1 a 3 (00:00-03:15)

### Diapositiva 1 - 55 segundos

El proyecto reconoce una letra del alfabeto ASL a partir de una imagen de una
mano. Trabajamos con 24 letras estáticas y dejamos fuera J y Z, que requieren
movimiento. La idea es apoyar ejercicios de práctica con imágenes controladas.
Para comparar las dos redes, miramos el porcentaje de aciertos y el F1 macro,
que le da el mismo peso a cada letra.

### Diapositiva 2 - 65 segundos

CRISP-DM ordena el trabajo. Definimos el problema, revisamos los datos,
separamos las particiones y normalizamos los píxeles dividiendo por 255. La
MLP recibe una lista de píxeles y la CNN conserva las filas y columnas.
Elegimos las configuraciones con validación y comparamos los candidatos
congelados en prueba. Revisamos sus errores y explicaciones, y el cierre del
flujo es una predicción sobre una imagen.

### Diapositiva 3 - 75 segundos

Con la semilla 42 quedaron 21.964 imágenes para entrenar, 5.491 para validar
y 7.172 de prueba oficial. Los índices coinciden con los del entrenamiento de
Jenaro y no hubo coincidencias exactas entre los dos CSV. La E gana 3,46
puntos de presencia en prueba y la R pierde 2,71. Por eso miramos F1 macro y
errores por letra. La fuente carece de metadatos demográficos para medir
equidad entre personas. Con este mismo split, Jenaro explica las pruebas de
optimización.

## Jenaro Marin - diapositivas 4 a 6 (03:20-06:35)

### Diapositiva 4 - 60 segundos

Reentrenamos las dos arquitecturas base en el mismo entorno. En total
registramos nueve configuraciones: las dos bases y siete cambios controlados.
En la MLP probamos Dropout, L2 y Batch Normalization. En la CNN probamos aumento
de datos, Batch Normalization, L2 y una tasa de aprendizaje menor. Cada
variante modifica una decision respecto de su propia base, sin acumular las
demas mejoras. Asi podemos relacionar el resultado con el cambio probado.
Mantenemos el mismo split, semilla 42, batch de 128 y un maximo de veinte
epocas. Todas las configuraciones comparten EarlyStopping con paciencia cuatro
y reduccion de tasa con paciencia dos. Ambos observan la perdida predictiva
de validacion. Las tecnicas son hipotesis que contrastamos con resultados, no
mejoras garantizadas.

### Diapositiva 5 - 65 segundos

Esta tabla reune las nueve configuraciones, incluidas las que rindieron peor.
Cada resultado corresponde al modelo guardado y recargado, evaluado sobre los
mismos 5.491 ejemplos de validacion. El criterio principal es F1 macro, que da
el mismo peso a cada letra. Para desempatar usamos la perdida predictiva de
validacion. Esta distincion importa con L2: la perdida total incorpora una
penalizacion que cambia entre configuraciones, por lo que comparamos la
entropia cruzada sin esa penalizacion. Si tambien empatan, priorizamos menos
parametros totales y finalmente el identificador. Conservamos suficientes
decimales para distinguir los resultados. Dentro de cada corrida conservamos
el checkpoint de menor entropia cruzada, aunque otra epoca tenga mayor
accuracy. El tiempo corresponde al entrenamiento. La seleccion usa
validacion y deja el test para la evaluacion final del siguiente bloque.

### Diapositiva 6 - 70 segundos

Seleccionamos MLP tres y CNN dos, ambas con Batch Normalization. Guardamos
los pesos de la época veinte en MLP y dieciocho en CNN. Las dos alcanzan F1
macro uno, igual que sus referencias. El desempate corresponde a la menor
pérdida predictiva de validación, sin sumar la penalización L2. En la MLP baja
aproximadamente de 0,0037 a 0,0001; la CNN también reduce esa pérdida frente a
su base. Las curvas muestran el proceso, con train medido durante el ajuste y
validación en modo inferencia. Aceptamos un costo: la MLP pasa de 35 a 45
segundos y la CNN de 219 a 325. Conservamos también los resultados negativos
de Dropout y augmentation. Como F1 está saturado, no afirmamos mejor accuracy
ni generalización externa. Entregamos los checkpoints seleccionados sin abrir
test; ahora Jason evaluará su rendimiento final y las limitaciones.

**Respaldo para preguntas de Jenaro, fuera del tiempo de exposición.**

- **¿Cómo sabemos que se usó la misma partición?** Coinciden las huellas
  SHA-256 del CSV de entrenamiento y de las filas elegidas para cada conjunto.
  Con la semilla 42 quedaron 21.964 imágenes de entrenamiento y 5.491 de
  validación, sin índices de fila compartidos.
  [Auditoría de Gonzalo](../reports/ep3/auditoria_datos.json) y
  [manifiesto de entrenamiento](../reports/ep3/reproducibilidad.json).
- **¿Por qué Batch Normalization si las bases ya tenían F1 de 1?** En cada
  arquitectura el F1 empató. Usamos la pérdida predictiva de validación para
  desempatar. La MLP bajó de 0,00371204 a 0,00010063 y la CNN de 0,00004778 a
  0,00001456. El F1 empatado solo describe este split de validación. El
  entrenamiento de ambas variantes tomó más tiempo.
  [Resultados y tiempos](../reports/ep3/resultados_experimentos.csv).
- **¿Qué recibe Jason?** Dos candidatos congelados antes de evaluar el test
  oficial de esta etapa. La elección del modelo para la demo va después de la
  comparación final. Las rutas, la época de los pesos, las huellas y el orden
  de las 24 clases están en el [manifiesto de selección](../reports/ep3/seleccion_modelos.json).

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
