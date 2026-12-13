NB = "005_evaluacion.ipynb"
C = {}
C[0] = r"""# 005 · Evaluación final en la prueba retenida y análisis de resultados

Visión por Computador 2026-2S. Trabajo final, propuesta 3: grietas en concreto.

Este es el único notebook que usa el conjunto de prueba (≈ 20 % de las fotos, separadas en el notebook 002). Responde a los dos criterios de mayor peso de la rúbrica: presentación de resultados y métricas (20 %) y análisis y conclusiones (35 %).

**Mapa del notebook**

| # | Sección | Rúbrica |
|---|---|---|
| 0 | Configuración y predicción en prueba (una sola vez) | |
| 1 | Cuadro comparativo de métricas con IC 95 % por bootstrap de fotos | Resultados |
| 2 | Curvas ROC y precisión-sensibilidad | Resultados |
| 3 | Matrices de confusión global y por superficie | Resultados |
| 4 | ¿Las diferencias entre modelos son reales? McNemar y bootstrap pareado | Análisis |
| 5 | Validación cruzada vs. prueba | Análisis |
| 6 | Desempeño por superficie | Análisis |
| 7 | Tabla de generalización cruzada entre superficies | Análisis |
| 8 | Calibración de probabilidades | Análisis |
| 9 | Punto de operación para inspección | Análisis |
| 10 | Análisis de errores | Análisis |
| 11 | Importancia de las características | Análisis |
| 12 | Costo computacional | Conclusiones |
| 13 | Conclusiones finales | Conclusiones |

**Por qué bootstrap por fotos.** Los recortes de una misma foto no son independientes. Por eso los IC se calculan remuestreando las ~47 fotos de prueba con reemplazo (1 000 réplicas) y no los recortes."""
C[2] = r"""## 0. Predicción en prueba

Se calculan las probabilidades de cada modelo final sobre la prueba. Además se define de antemano un ensamble por votación suave: el promedio de las probabilidades del mejor clasificador clásico y de la CNN. Combina características diseñadas y aprendidas, que deberían equivocarse en casos distintos."""
C[4] = r"""## 1. Cuadro comparativo de métricas en prueba

Cada celda es **valor [IC 95 %]**, con IC por bootstrap de fotos. Primero la exactitud balanceada, luego sensibilidad y especificidad, luego precisión y F1 de la clase con grieta, y al final AUC-ROC y AP."""
C[7] = r"""## 2. Curvas ROC y precisión-sensibilidad

La ROC muestra el compromiso entre sensibilidad y especificidad al mover el umbral. Con 15 % de positivos la curva precisión-sensibilidad es más informativa: una especificidad de 0,9 parece buena, pero con 6 sanos por cada grieta puede significar que la mitad de las alarmas son falsas. La línea horizontal de la curva PR es la prevalencia, que es el AP de un clasificador al azar."""
C[9] = r"""## 3. Matrices de confusión

Global y por superficie, en conteos y normalizadas por fila (la diagonal normalizada es la sensibilidad para C y la especificidad para U). Se muestran el mejor modelo y la CNN."""
C[11] = r"""## 4. ¿Las diferencias entre modelos son estadísticamente reales?

Dos pruebas pareadas (los modelos se evalúan sobre las mismas imágenes):

1. **McNemar:** mira solo los recortes donde los dos modelos no coinciden. Trata los recortes como independientes, así que es algo optimista; se ajusta por Holm.
2. **Bootstrap pareado por fotos:** con los mismos remuestreos de la sección 1 se calcula la diferencia de exactitud balanceada y de AUC entre el mejor modelo y cada uno de los demás. Si el IC 95 % no incluye el 0, la diferencia es significativa. Esta es la prueba principal."""
C[13] = r"""## 5. Validación cruzada vs. prueba

Si la exactitud balanceada en prueba cae dentro del rango de la validación cruzada, el protocolo del 004 estimó bien el desempeño. Una caída grande indicaría sobreajuste al elegir hiperparámetros o que las fotos de prueba son más difíciles."""
C[15] = r"""## 6. Desempeño por superficie

1. Métricas del mejor modelo por superficie con IC por fotos.
2. **¿El error depende de la superficie?** Regresión logística del acierto con superficie × clase y prueba de razón de verosimilitudes de cada término. Se usan errores estándar agrupados por foto."""
C[18] = r"""## 7. Tabla de generalización cruzada

El mejor clasificador clásico se entrenó con una sola superficie (filas) y se evalúa en la prueba de cada superficie (columnas). La diagonal es el desempeño en la misma superficie; fuera de la diagonal, en una superficie nueva. La última fila es el modelo entrenado con las tres.

La caída por transferencia (diagonal − fuera de diagonal) se estima con IC por bootstrap de fotos. Si es grande, el modelo aprende la textura de cada superficie más que la grieta."""
C[20] = r"""## 8. Calibración

¿Una probabilidad de 0,7 significa que 7 de cada 10 de esos recortes tienen grieta? El diagrama de fiabilidad lo muestra y la puntuación de Brier lo resume. Los modelos entrenados con pesos o submuestreo sobreestiman la probabilidad de grieta, porque entrenaron con una prevalencia de 50 %. Eso no cambia la decisión, pero la salida no se puede leer como probabilidad real sin recalibrar."""
C[22] = r"""## 9. Punto de operación para inspección

En una inspección real primero se decide cuántas grietas se acepta perder. Si el objetivo es sensibilidad ≥ 0,90, el umbral se elige con las probabilidades fuera de pliegue del entrenamiento (004) y se aplica a la prueba sin cambiarlo. Así se ve qué especificidad y qué carga de revisión cuesta esa sensibilidad."""
C[24] = r"""## 10. Análisis de errores

### 10.1 Galerías

Los errores más seguros del mejor modelo: falsos positivos con mayor probabilidad y falsos negativos con menor probabilidad."""
C[26] = r"""### 10.2 ¿Qué distingue a un error?

Se comparan algunas características entre falsos positivos y verdaderos negativos (¿qué hace que un parche sano parezca agrietado?) y entre falsos negativos y verdaderos positivos (¿qué grietas se escapan?), con δ de Cliff, IC y FDR. Por ejemplo, si los falsos positivos tienen alineación con los ejes alta, son juntas. Si los falsos negativos tienen poca respuesta lineal, son grietas muy finas o de bajo contraste."""
C[29] = r"""## 11. Importancia de las características

Importancia por permutación sobre la prueba: cuánto baja la exactitud balanceada si se baraja una característica. Se repite 10 veces. A diferencia de la importancia por impureza del Random Forest, no favorece a las variables con muchos valores distintos."""
C[31] = r"""## 12. Costo computacional

Tiempo de inferencia por imagen, sin contar la extracción de características ni el preprocesamiento."""
C[33] = r"""## 13. Conclusiones finales

> Esta sección es la que más pesa en la rúbrica (35 %). Escribirla con los números de las secciones 1 a 12. Guía:

**Qué se hizo.** Un párrafo con la cadena completa: partición por foto → expansión p1–p99 + mediana + realce lineal → ~70 características + HOG → selección hacia adelante → 8 clasificadores, 4 estrategias de desbalance y una CNN, comparados con validación cruzada por foto y evaluados una sola vez en 47 fotos de prueba.

**Resultados.**
1. Mejor modelo con su exactitud balanceada, sensibilidad, especificidad y F1 de C con IC.
2. Si la diferencia con el segundo es significativa (sección 4). Si el IC incluye 0, los modelos son equivalentes con estos datos.
3. Clásico vs CNN vs votación: ¿la combinación mejora?

**Por qué difieren.**
4. Por superficie (sección 6): dónde falla más y si la prueba lo confirma.
5. Generalización cruzada (sección 7): caída al cambiar de superficie, con su IC.
6. Errores (sección 10): qué son los falsos positivos (juntas, bordes, sombras) y los falsos negativos (grietas finas, poca respuesta lineal).
7. Validación cruzada vs prueba (sección 5): si hubo optimismo.

**Recomendación.** Qué modelo y qué umbral usar en una inspección (sección 9).

**Limitaciones.** Etiquetas por recorte y no por píxel; dependencia entre recortes de una foto (230 fotos); SVM entrenado con submuestra; CNN entrenada en CPU; probabilidades descalibradas por los pesos de clase.

**Trabajo futuro.** Recalibración (Platt o isotónica), juntas sintéticas como negativos difíciles, transferencia de aprendizaje y evaluación sobre fotos completas reconstruidas."""
REFS = r"""## Referencias

- Material del curso Visión por Computador 2026-2S: clases 2, 3 y 6, rúbrica del trabajo final y propuesta 3.
- Efron, B. y Tibshirani, R. (1993). An Introduction to the Bootstrap.
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages.
- Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms."""
