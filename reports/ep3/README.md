# Evidencias EP3

Esta carpeta concentra las evidencias nuevas de optimizacion y auditoria. Los
archivos historicos de EP1 y EP2 no deben sobrescribirse.

## Archivos esperados

- `plan_experimentos.csv`: factores comparados, condiciones comunes y responsable.
- `resultados_experimentos.csv`: metricas de entrenamiento y validacion de
  todas las configuraciones.
- `histories/`: historial por epoca para las nueve configuraciones.
- `seleccion_modelos.json`: criterio y configuracion elegida antes del test.
- `metricas_test_final.csv`: evaluacion unica de MLP y CNN seleccionadas.
- `metricas_por_clase.csv`: precision, recall, F1 y soporte por letra.
- `auditoria_sesgos.md`: alcance, sesgos observables, limitaciones y medidas.
- `reproducibilidad.json`: semillas, versiones, hashes y entorno.

Las curvas de cada corrida estan en `images/ep3/`. El directorio `models/ep3/`
contiene los dos modelos elegidos, listos para evaluacion. `seleccion_modelos.json`
registra las huellas de esos archivos para identificar los pesos exactos.

## Reglas de evidencia

1. Seleccionar hiperparametros con validacion, nunca con el test.
2. Cambiar un hiperparametro a la vez respecto de la linea base.
3. Registrar tambien experimentos con peores resultados.
4. Mantener la misma particion, semilla y presupuesto cuando se comparen
   configuraciones.
5. No afirmar equidad demografica: Sign Language MNIST no entrega atributos
   suficientes para medirla.
6. Identificar claramente resultados historicos y resultados nuevos de EP3.
