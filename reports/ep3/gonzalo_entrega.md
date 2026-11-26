# Entrega de Gonzalo - EP3

## Estado

El bloque asignado a Gonzalo esta completado. Jenaro y Jason pueden continuar
sin volver a cargar, limpiar o dividir los datos.

## Trabajo realizado

- definicion del problema, alcance, objetivos y KPIs;
- aplicacion de CRISP-DM al proyecto;
- documentacion del Pipeline Integrado y control de fuga de informacion;
- verificacion de 27.455 filas de train, 7.172 de test, 784 pixeles y 24
  clases;
- verificacion de nulos, rango 0-255, duplicados y etiquetas conflictivas;
- comparacion de la distribucion de clases entre train y test;
- registro de hashes SHA-256, semilla 42 y normalizacion;
- analisis de limitaciones, sesgos observables y reproducibilidad;
- informe, README, notebook y diapositivas 1 a 3.

## Hallazgos que los otros bloques deben considerar

1. No se detectaron filas exactas duplicadas ni hashes de imagen compartidos
   entre train y test.
2. El soporte de train varia entre 957 imagenes para E y 1.294 para R; la
   razon maximo/minimo es 1,3521.
3. La composicion cambia entre particiones. E aumenta 3,458 puntos
   porcentuales en test y R disminuye 2,705 puntos.
4. Por este cambio de distribucion no basta con accuracy: deben reportarse F1
   macro, metricas por clase y matriz de confusion.
5. El dataset no contiene atributos demograficos suficientes para afirmar
   equidad entre grupos de personas.

## Archivos entregados

- `scripts/auditar_datos_ep3.py`
- `reports/ep3/auditoria_datos.json`
- `reports/ep3/comparacion_distribuciones.csv`
- `images/ep3/distribucion_clases.png`
- `images/ep3/distribucion_train_test.png`
- `notebooks/04_sign_language_mnist_ep3_pipeline.ipynb`
- `INFORME_TECNICO_EP3.md`
- `presentation/base_ep3.md`
- `presentation/guion_ep3.md`

## Continuacion para Jenaro

Trabajar sobre el split existente con semilla 42. Ejecutar el plan de
`reports/ep3/plan_experimentos.csv`, cambiar un hiperparametro a la vez y
seleccionar una MLP y una CNN usando validacion, sin consultar test.

## Continuacion para Jason

Recibir las dos configuraciones congeladas por Jenaro, evaluar test una sola
vez, generar metricas por clase, matrices y XAI, y completar la comparacion y
la recomendacion final.
