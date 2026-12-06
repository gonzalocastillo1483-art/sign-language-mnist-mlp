# Reparto de trabajo EP3

La EP3 reutiliza el Pipeline de EP1 y EP2. El objetivo no es rehacer la
solucion, sino optimizarla, auditarla y justificar la seleccion del modelo
final con evidencia experimental.

## Gonzalo Castillo: negocio, datos, Pipeline y etica

Responsabilidades tecnicas:

- Definir el problema de negocio, objetivos y KPIs.
- Explicar CRISP-DM y el Pipeline Integrado de principio a fin.
- Verificar carga, calidad, distribucion de clases, normalizacion, splits y
  trazabilidad de los datos.
- Auditar sesgos que puedan observarse con las variables disponibles y dejar
  explicito que el dataset no contiene atributos demograficos suficientes para
  medir equidad entre grupos de personas.
- Evaluar fortalezas, riesgos y mejoras futuras del Pipeline.
- Mantener README, estructura del repositorio y reproducibilidad.

Entregables en GitHub:

- Secciones 1 a 4 y 10 del informe EP3.
- Secciones iniciales del notebook: problema, KPIs, CRISP-DM, EDA y datos.
- Evidencias de calidad y distribucion en `reports/ep3/` e `images/ep3/`.
- Diapositivas 1, 2 y 3.

Commits sugeridos:

- `documenta problema KPIs y Pipeline Integrado de la EP3`
- `agrega auditoria de datos sesgos y reproducibilidad`

## Jenaro Marin: regularizacion y optimizacion controlada

Responsabilidades tecnicas:

- Implementar las variantes optimizadas de MLP y CNN.
- Comparar Dropout, aumento de datos, Batch Normalization, L2 y tasa de
  aprendizaje inicial. Early Stopping es común a las nueve corridas.
- Modificar un hiperparametro a la vez respecto de una linea base.
- Elegir una configuración por arquitectura con F1 macro de validación y
  desempatar por pérdida predictiva de validación, sin sumar la penalización
  L2. Entregar los dos modelos elegidos para la evaluación oficial.
- Generar curvas de aprendizaje, tiempos y tablas de configuraciones.
- Justificar la configuracion candidata de cada arquitectura.

Entregables en GitHub:

- Codigo modular de modelos y experimentos.
- Secciones 5 y 6 del informe EP3.
- Bloque de optimizacion del notebook.
- `reports/ep3/resultados_experimentos.csv` y curvas en `images/ep3/`.
- Diapositivas 4, 5 y 6.

Commits sugeridos:

- `implementa regularizacion para MLP y CNN en la EP3`
- `ejecuta busqueda controlada de hiperparametros`
- `documenta seleccion de configuraciones por validacion`

## Jason Aguilera: evaluacion, XAI y seleccion final

Responsabilidades tecnicas:

- Evaluar una sola vez en test las configuraciones seleccionadas por
  validacion.
- Calcular accuracy, precision, recall y F1 macro, matrices de confusion y
  metricas por clase.
- Analizar errores, clases debiles y brechas de generalizacion.
- Aplicar e interpretar XAI: Grad-CAM para CNN y una tecnica apropiada para el
  MLP si el tiempo lo permite.
- Comparar MLP y CNN en calidad predictiva, generalizacion, costo e
  interpretabilidad.
- Justificar el modelo final e identificar limitaciones y mejoras.

Entregables en GitHub:

- Scripts y reportes de auditoria en `reports/ep3/`.
- Secciones 7, 8 y 9 del informe EP3.
- Bloque final del notebook.
- Matrices, graficos XAI y comparacion final en `images/ep3/`.
- Diapositivas 7, 8, 9 y 10.

Commits sugeridos:

- `audita metricas errores y sesgos de los modelos EP3`
- `agrega explicabilidad y comparacion final MLP CNN`
- `justifica seleccion del modelo final de la EP3`

## Orden para trabajar y pushear

Todos trabajan sobre la rama `ep3-optimizacion`. Antes de comenzar:

```powershell
git switch ep3-optimizacion
git pull origin ep3-optimizacion
```

Despues de completar un bloque:

```powershell
git add <archivos-de-su-bloque>
git commit -m "mensaje descriptivo en espanol"
git push origin ep3-optimizacion
```

Orden recomendado para archivos compartidos:

1. Gonzalo completa datos, EDA y estructura.
2. Jenaro hace `git pull`, agrega experimentos y pushea resultados.
3. Jason hace `git pull`, agrega auditoria y seleccion final.
4. Gonzalo hace `git pull` y revisa consistencia de README, informe, notebook
   y presentacion.

No se debe editar simultaneamente `INFORME_TECNICO_EP3.md`, el notebook o la
presentacion. Cada integrante debe avisar al grupo cuando comience y termine
de modificar uno de esos archivos.

## Presentacion oral: 10 minutos exactos

| Tiempo | Responsable | Contenido |
| --- | --- | --- |
| 00:00-03:15 | Gonzalo | Problema, KPIs, Pipeline, EDA y riesgos de datos |
| 03:15-03:20 | Gonzalo/Jenaro | Cambio de expositor |
| 03:20-06:35 | Jenaro | Regularizacion, experimentos e hiperparametros |
| 06:35-06:40 | Jenaro/Jason | Cambio de expositor |
| 06:40-10:00 | Jason | Auditoria, XAI, comparacion, modelo final y cierre |

Los tres deben conocer el trabajo completo. La pauta indica que las preguntas
pueden ser cruzadas y que la evaluacion oral es individual.
