NB = "003_caracteristicas.ipynb"
C = {}
C[0] = r"""# 003 · Extracción, análisis estadístico y selección de características

Visión por Computador 2026-2S. Trabajo final, propuesta 3: grietas en concreto.

El notebook 002 dejó cada recorte como una imagen normalizada, un mapa de realce y una máscara binaria. Aquí se describe cada recorte con un vector de números, se analiza qué tan discriminante y qué tan variable es cada característica, y se eligen las que pasan al clasificador.

**Mapa del notebook**

| # | Sección |
|---|---|
| 0 | Configuración y datos de entrada |
| 1 | Las familias de características y por qué |
| 2 | Extracción sobre las 56 092 imágenes |
| 3 | Control de calidad |
| 4 | Análisis de variabilidad de cada característica (solo entrenamiento) |
| 5 | Selección: filtro, selección hacia adelante, estabilidad, PCA |
| 6 | Representaciones que pasan al notebook 004 |
| 7 | Conclusiones |

**Regla:** el análisis y la selección se hacen solo con entrenamiento. Si la prueba influyera en la selección, la métrica final saldría sesgada."""
C[2] = r"""## 1. Familias de características

Se buscan características que separen las clases, que sean estables dentro de cada clase, que no sean redundantes y que sean pocas. Se extraen cinco familias interpretables y HOG como comparación:

| Prefijo | Familia | Qué mide en una grieta |
|---|---|---|
| `po_` | Primer orden: media, desviación, asimetría, curtosis, entropía, uniformidad, percentiles | La grieta añade una cola oscura al histograma |
| `glcm_` | Co-ocurrencia (Haralick) a 1, 3 y 5 px: contraste, disimilitud, homogeneidad, energía, correlación; media y rango entre 4 ángulos | La grieta hace que la textura dependa de la dirección |
| `bor_` | Gradiente Sobel y Prewitt, densidad de Canny, coherencia, dispersión de la orientación | La grieta concentra el gradiente en una dirección |
| `lin_` | Respuesta del realce lineal: percentiles, fracción sobre T, anisotropía | Intensidad de la estructura lineal oscura |
| `forma_` | Componente mayor de la máscara: área, perímetro, ejes, excentricidad, solidez, Feret, circularidad, longitud y tortuosidad del esqueleto, rectitud, alineación con los ejes, momentos de Hu, número de Euler | Grieta: larga, delgada y sinuosa. Junta: larga pero recta y horizontal o vertical |
| HOG | Histograma de gradientes orientados (324 valores) | Representación densa para comparar |

El código está en `lib_grietas/caracteristicas.py`."""
C[5] = r"""## 2. Extracción sobre todo el dataset

Se procesan las 56 092 imágenes en paralelo y por lotes. El resultado se guarda en `salidas/caracteristicas.csv.gz` y `salidas/hog.npy`. Si ya existen, se cargan (con `RECALCULAR = True` se vuelve a extraer). En un portátil de 8 núcleos tarda entre 5 y 10 minutos."""
C[7] = r"""## 3. Control de calidad

Se revisan valores faltantes o infinitos, características constantes y rangos. Una característica con más del 95 % de valores iguales (por ejemplo, ceros cuando la máscara está vacía) se marca para revisión."""
C[9] = r"""## 4. Análisis estadístico de la variabilidad de cada característica

Solo con entrenamiento. Cuatro preguntas:

1. **¿Separa las clases?** δ de Cliff y AUC por superficie, con IC por bootstrap y p-valores de Mann-Whitney ajustados por Benjamini-Hochberg.
2. **¿Qué explica su variabilidad?** ANOVA superficie × clase sobre rangos. Una buena característica tiene η² de clase alto y η² de superficie e interacción bajos.
3. **¿Depende de la foto?** ICC por foto. Un ICC alto indica que mide sobre todo condiciones de adquisición.
4. **¿Es redundante?** Correlación de Spearman y agrupamiento jerárquico.

Con n ≈ 45 000 casi todo sale significativo, así que las decisiones se basan en los tamaños de efecto."""
C[13] = r"""**Cómo leer el gráfico.** Arriba a la izquierda están las características ideales: separan C de U sin depender de la superficie. Abajo a la derecha están las que describen sobre todo el tipo de concreto, que pueden fallar en superficies nuevas. Las líneas punteadas marcan η² = 0,06 (efecto mediano) y η² = 0,14 (grande)."""
C[16] = r"""## 5. Selección de características

Con demasiadas características el clasificador se ajusta al ruido. Se comparan cuatro métodos:

1. **Filtro:** ordenar por |δ de Cliff| e información mutua y quitar redundantes (una por grupo con |ρ| ≥ 0,9).
2. **Selección hacia adelante:** se parte de cero y en cada paso se agrega la característica que más sube la exactitud balanceada de una regresión logística, medida con los 5 pliegues por foto.
   *Regla de parada:* el k más pequeño cuya media está a menos de un error estándar del mejor (regla 1-SE).
3. **Estabilidad:** regresión logística con L1 en 50 submuestras de la mitad de las fotos. Una característica elegida en más del 70 % de las veces es robusta.
4. **PCA:** cuántas componentes explican el 95 % de la varianza y cómo se ven las clases en las dos primeras."""
C[22] = r"""## 6. Representaciones que pasan al modelado

La propuesta pide comparar la ruta clásica y la CNN con la misma partición y las mismas métricas. Se dejan cuatro representaciones:

| Representación | Contenido | Para qué |
|---|---|---|
| `R1_seleccion` | las k características de la selección hacia adelante | modelo compacto e interpretable |
| `R2_completa` | todas las características que pasaron el control de calidad | ver si la selección pierde información |
| `R3_hog` | HOG reducido con PCA al 95 % | descriptor denso |
| `R4_cnn` | imagen normalizada a `tam_cnn` px | aprendizaje de características (004) |"""
C[24] = r"""## 7. Conclusiones de la extracción y selección

> Completar con los números de la ejecución. Qué debe decir cada punto:

1. **Matriz final:** cuántas características por familia y qué porcentaje de recortes tiene máscara vacía en C y en U.
2. **Las más discriminantes:** las 5 primeras con su δ y AUC. En la corrida de verificación encabezaban la asimetría del histograma (δ ≈ [−0,37]) y la longitud del eje mayor y el Feret de la componente mayor (δ ≈ [0,35]). Ninguna sola supera AUC ≈ [0,69], así que conviene combinarlas.
3. **Dependencia de la superficie:** las de forma tienen η²(clase) ≈ [0,06–0,08] y η²(superficie) ≈ [0,13–0,15]; las de respuesta lineal y primer orden dependen mucho más de la superficie (η² ≈ [0,3–0,4]) y pueden fallar al cambiar de superficie.
4. **ICC por foto:** qué familias dependen más de la adquisición.
5. **Redundancia:** cuántos grupos con |ρ| ≥ 0,9 hay.
6. **Selección hacia adelante:** k elegido, exactitud balanceada con IC y desde qué paso las mejoras dejan de ser significativas.
7. **Estabilidad:** cuántas de las elegidas aparecen en al menos el 70 % de las submuestras.
8. **PCA:** cuántas componentes para el 95 % y si C y U se separan en el plano PC1–PC2."""
REFS = r"""## Referencias

- Material del curso Visión por Computador 2026-2S: clases 2 y 3, taller de extracción de características y modelos supervisados, rúbrica del trabajo final y propuesta 3.
- Haralick, R. M., Shanmugam, K. y Dinstein, I. (1973). Textural features for image classification.
- Breiman, L. et al. (1984). Classification and Regression Trees (regla 1-SE).
- Meinshausen, N. y Bühlmann, P. (2010). Stability selection.
- Benjamini, Y. y Hochberg, Y. (1995). Controlling the false discovery rate."""
