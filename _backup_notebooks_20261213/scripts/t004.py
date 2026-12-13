NB = "004_modelado.ipynb"
C = {}
C[0] = r"""# 004 · Modelado: clasificadores clásicos, desbalance, representaciones y CNN

Visión por Computador 2026-2S. Trabajo final, propuesta 3: grietas en concreto.

Con las características del notebook 003 se entrenan y comparan varios clasificadores, se prueban tres estrategias contra el desbalance y se entrena una CNN. Todo se mide con validación cruzada de 5 pliegues agrupada por foto, solo con entrenamiento. La prueba retenida se usa una sola vez, en el notebook 005.

**Mapa del notebook**

| # | Sección |
|---|---|
| 0 | Configuración, datos y protocolo |
| 1 | Métricas y por qué |
| 2 | Línea base: regla de un umbral |
| 3 | Experimento de desbalance: 3 clasificadores × 4 estrategias |
| 4 | Comparación de clasificadores (LR, árbol, KNN, SVM, RF, AdaBoost, bagging, subespacios aleatorios) |
| 5 | Comparación de representaciones (selección, completa, HOG) |
| 6 | Fuga de información medida: partición por recorte vs por foto |
| 7 | CNN con la misma partición |
| 8 | Modelos finales para el notebook 005 |"""
C[2] = r"""### 0.1 Protocolo de validación

- **Pliegues:** los 5 de `fold_cv`, agrupados por foto. Se entrena con 4 y se evalúa en el quinto. Todo lo que aprende de los datos (estandarización, PCA, submuestreo, umbral) se ajusta dentro del pliegue de entrenamiento con `Pipeline`.
- **Hiperparámetros:** rejillas pequeñas evaluadas con los mismos pliegues. Por eso el puntaje del mejor es un poco optimista, pero afecta a todos los modelos por igual. La cifra sin sesgo sale de la prueba (005).
- **Costo:** el SVM RBF es lento con muchos datos, así que se entrena con una submuestra de `N_SVM` recortes por pliegue.
- **Registro:** las métricas por pliegue se guardan en `salidas/modelado/cv_scores.csv` y las probabilidades fuera de pliegue (OOF) se guardan para el 005."""
C[3] = r"""## 1. Métricas

Con 15 % de grietas, un modelo que siempre diga "sin grieta" tiene 85 % de exactitud y no sirve. Por eso se usan:

| Métrica | Fórmula | Por qué |
|---|---|---|
| **Exactitud balanceada** (principal) | (sensibilidad + especificidad)/2 | No depende de la prevalencia |
| Sensibilidad (recall de C) | TP/(TP+FN) | No ver una grieta es el error más caro |
| Especificidad | TN/(TN+FP) | Cada falso positivo es un parche revisado en vano |
| Precisión de C | TP/(TP+FP) | De lo marcado, cuánto es grieta |
| **F1 de C** | 2·P·R/(P+R) | Resume precisión y sensibilidad de la clase rara |
| MCC | correlación entre predicción y realidad | Usa las cuatro celdas; robusta al desbalance |
| AUC-ROC | área bajo la curva ROC | Calidad del ordenamiento, sin umbral |
| **AP** | área bajo la curva precisión-sensibilidad | Más informativa que AUC-ROC con desbalance |"""
C[5] = r"""## 2. Línea base: una sola característica y un umbral

Antes de cualquier clasificador se fija el piso: la mejor regla de un umbral sobre una característica (la primera de la selección hacia adelante). Un modelo que no supere esta línea base no justifica su complejidad."""
C[7] = r"""## 3. Experimento de desbalance

Se comparan tres formas de tratar el desbalance, más la referencia sin tratamiento:

| Estrategia | Qué hace | Costo |
|---|---|---|
| `ninguna` | entrena con la distribución real (≈ 15 % C) | referencia |
| `submuestreo` | descarta recortes U al azar hasta 1:1 dentro de cada superficie | pierde ~80 % de los recortes U |
| `pesos` | pondera cada recorte con w = n_s/(2·n_clase,s) dentro de su superficie s | ninguno |
| `umbral` | entrena sin tratamiento y mueve el umbral al que maximiza la exactitud balanceada (elegido con los otros pliegues) | ninguno |

Se cruzan con regresión logística, SVM RBF y Random Forest sobre R1. Es un diseño 3 × 4 con el pliegue como bloque, analizado con un ANOVA de dos vías:

`exactitud_bal ~ modelo + estrategia + modelo:estrategia + pliegue`

La interacción indica si la mejor estrategia depende del clasificador."""
C[13] = r"""## 4. Comparación de los clasificadores

Con R1 y la estrategia elegida se comparan estos clasificadores, cada uno con una rejilla pequeña de hiperparámetros:

| Clasificador | Hiperparámetros explorados |
|---|---|
| Regresión logística | C ∈ {0,01; 0,1; 1; 10} |
| Árbol de decisión | profundidad ∈ {4, 8, 12} |
| KNN | k ∈ {5, 15, 31} (distancia ponderada) |
| SVM RBF | C ∈ {1, 10}, γ ∈ {scale, 0,02} |
| Random Forest | max_features ∈ {sqrt, 0,4}, hojas mín. ∈ {1, 5} |
| AdaBoost | tasa ∈ {0,3; 1,0}, árboles de profundidad 2 |
| Bagging de árboles | 100 árboles completos |
| Subespacios aleatorios | 100 árboles, cada uno con 50 % de las características |

Se comparan con la prueba de Friedman (bloques = pliegues) y con la t corregida de Nadeau-Bengio del mejor contra cada uno. La t corregida es necesaria porque los conjuntos de entrenamiento de los pliegues se solapan."""
C[17] = r"""## 5. Comparación de representaciones

¿Cuánto aporta la selección? ¿HOG supera a las características diseñadas? Se cruzan representaciones con LR, SVM RBF y RF y se analiza con ANOVA:

- **R1:** selección hacia adelante (003).
- **R2:** todas las características.
- **R3:** HOG reducido con PCA al 95 % (la PCA se ajusta dentro de cada pliegue).
- **R1+R3:** las dos juntas, para ver si se complementan."""
C[20] = r"""## 6. Fuga de información medida

El mismo modelo (Random Forest, R1, estrategia elegida) se evalúa con dos particiones de 5 pliegues: agrupada por foto y aleatoria por recorte. La diferencia es cuánto se inflan las métricas al partir al azar. Se prueba con la t corregida y se reporta su IC."""
C[22] = r"""## 7. CNN con la misma partición

Arquitectura de la CNN, con entrada en gris:

| Etapa | Salida (entrada de `tam_cnn` px) | Función |
|---|---|---|
| Entrada gris normalizada (002) | 1 × T × T | píxeles en [0, 1] |
| Conv 3×3, 32 + ReLU + MaxPool 2 | 32 × T/2 × T/2 | bordes y contrastes locales |
| Conv 3×3, 64 + ReLU + MaxPool 2 | 64 × T/4 × T/4 | combina patrones locales |
| Conv 3×3, 128 + ReLU + MaxPool 2 | 128 × T/8 × T/8 | patrones más complejos |
| Flatten + Dense 128 + ReLU | 128 | clasificación intermedia |
| Dropout 0,5 + salida sigmoide | 1 | probabilidad de grieta |

**Decisiones:**
- **Resolución:** `tam_cnn`, elegida en el notebook 002.
- **Desbalance:** pérdida BCE ponderada con `pesos_por_superficie` y umbral de 0,5.
- **Aumento de datos:** reflexiones y rotaciones de 90°. No se usa zoom porque cambiaría el ancho de la grieta.
- **Parada temprana:** hasta `EPOCAS` épocas; se guarda el modelo con mejor AUC en un pliegue de validación interna distinto del evaluado.
- **Validación cruzada:** para el pliegue k se entrena con 3 pliegues, se detiene con el pliegue (k+1) mod 5 y se evalúa en k. Así la CNN tiene 5 puntajes comparables con los clasificadores clásicos.
- **CPU:** cada época usa una muestra de `MUESTRAS_EPOCA` recortes. Con GPU o MPS se puede subir."""
C[27] = r"""## 8. Resumen de la validación cruzada y modelos finales

Se reentrenan con todo el entrenamiento los modelos que pasan al notebook 005:
- el mejor clasificador clásico con R1 y la estrategia elegida,
- Random Forest y SVM con R1,
- el mejor modelo con HOG (R3),
- la CNN (4 pliegues para entrenar y parada temprana en el quinto),
- y el mejor clasificador clásico entrenado por superficie, para la tabla de generalización cruzada.

El umbral de los modelos con estrategia `umbral` se fija con todas las predicciones OOF."""
C[31] = r"""## 9. Conclusiones del modelado

> Completar con los números de la ejecución. Guía:

1. **Línea base:** exactitud balanceada de la regla de un umbral.
2. **Desbalance (sección 3):** qué estrategia gana, si la diferencia contra "ninguna" es significativa y si la mejor estrategia depende del clasificador. El submuestreo descarta ~70 % de los datos.
3. **Clasificadores (sección 4):** ranking con IC, resultado de Friedman y qué modelos no se distinguen del mejor. Los ensambles de árboles suelen ganar porque manejan fronteras no lineales e interacciones entre características.
4. **Representaciones (sección 5):** ¿R1 pierde frente a R2? ¿HOG aporta solo o combinado?
5. **Fuga (sección 6):** cuánto infla la partición aleatoria cada métrica. Es la cifra que justifica partir por foto.
6. **CNN (sección 7):** curvas de aprendizaje, puntaje y diferencia con el mejor clásico. Relación entre cantidad de datos, costo de CPU y desempeño."""
REFS = r"""## Referencias

- Material del curso Visión por Computador 2026-2S: clases 2, 3, 4, 5 y 6, taller de CNN (Pizza/Not Pizza), rúbrica del trabajo final y propuestas 3 y 4.
- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. Journal of Machine Learning Research, 7.
- Nadeau, C. y Bengio, Y. (2003). Inference for the generalization error. Machine Learning, 52."""
