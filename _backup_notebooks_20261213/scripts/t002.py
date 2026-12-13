NB = "002_preprocesamiento.ipynb"
C = {}
C[0] = r"""# 002 · Preprocesamiento de SDNET2018 y partición de los datos

Visión por Computador 2026-2S. Trabajo final, propuesta 3: grietas en concreto para inspección de infraestructura.

El notebook 001 dejó varias decisiones: trabajar en gris, recuperar contraste, suavizar antes del gradiente, corregir el fondo, partir por foto original y no confiar en la umbralización global. También quedó pendiente cómo no confundir grietas con juntas del concreto (foto W7069). Aquí se elige la cadena de preprocesamiento con un experimento y se fija la partición de datos que usan los notebooks siguientes.

**Mapa del notebook**

| # | Sección | Etapa |
|---|---|---|
| 0 | Configuración | |
| 1 | Inventario y verificación | Adquisición |
| 2 | Partición por foto original: prueba retenida, 5 pliegues de validación y verificación | Metodología |
| 3 | Conjunto de afinación (solo entrenamiento) | Metodología |
| 4 | Las etapas: normalización, suavizado, realce lineal | Procesamiento |
| 5 | Experimento factorial para elegir la cadena: AUC por pliegue, ANOVA, Friedman–Nemenyi | Procesamiento |
| 6 | Umbral de la máscara y su tasa de falsa alarma | Segmentación |
| 7 | ¿El preprocesamiento reduce la variabilidad de adquisición? | Procesamiento |
| 8 | Grietas vs. juntas (foto W7069) | Segmentación |
| 9 | Resolución de entrada para la CNN | Procesamiento |
| 10 | Artefactos guardados y conclusiones | |

**Regla:** ningún parámetro se elige mirando el conjunto de prueba. La partición se hace primero y todo lo demás usa solo entrenamiento."""
C[1] = r"""## 0. Configuración

Además de `cv2`, `numpy` y `matplotlib` se usan `scipy` y `statsmodels` (pruebas estadísticas), `scikit-learn` (partición agrupada y AUC) y `joblib` (procesamiento en paralelo). Instalación: `pip install -r ../requirements.txt`."""
C[3] = r"""## 1. Inventario y verificación

Se reconstruye el inventario del notebook 001 con rutas relativas a la carpeta del dataset, para que los CSV sirvan en cualquier computador."""
C[5] = r"""## 2. Partición por foto original

### 2.1 Por qué y cómo

En el notebook 001 se vio que todas las fotos aportan recortes de ambas clases y que buena parte de la variabilidad se explica por la foto de origen. Si se parte por recorte, el modelo ve en prueba recortes "hermanos" de los de entrenamiento y la métrica sale inflada.

Se usa `StratifiedGroupKFold`:
- **grupos** = `id_foto`: cada foto queda completa en un solo lado;
- **estratos** = superficie × clase: cada lado conserva más o menos las mismas proporciones.

Dos niveles:
1. **Prueba retenida** (≈ 20 % de las fotos). Se usa una sola vez, en el notebook 005.
2. **5 pliegues de validación cruzada** dentro del 80 % restante (`fold_cv`), también por foto. Se usan aquí, en 003 y en 004.

También se guarda una partición aleatoria por recorte (`particion_aleatoria`). No se usa para decidir nada: el notebook 004 la usa para medir cuánto inflan las métricas la fuga de información, como sugiere la propuesta 4."""
C[7] = r"""### 2.2 Verificación de la partición

1. Que no haya fotos compartidas entre entrenamiento y prueba, ni entre pliegues.
2. Que la composición superficie × clase sea parecida en entrenamiento y prueba (χ² de homogeneidad; se busca un p-valor alto).
3. Tamaño de cada pliegue en recortes y en fotos."""
C[9] = r"""**Lectura.** Como cada foto entra completa, las proporciones no pueden ser exactamente iguales. Lo importante es que la V de Cramér sea pequeña (< 0,1): las diferencias que quedan son despreciables aunque el χ² las detecte por el gran número de recortes."""
C[10] = r"""## 3. Conjunto de afinación

Para comparar muchas configuraciones no hace falta procesar 45 mil imágenes. Se toman, solo de entrenamiento, hasta `N_AFIN` recortes por pliegue × superficie × clase. Al conservar el pliegue, cada medición se repite en 5 grupos de fotos distintos y se pueden hacer pruebas estadísticas."""
C[12] = r"""## 4. Las etapas del preprocesamiento

Las funciones quedan en `lib_grietas/preprocesamiento.py` para que los notebooks 003 a 005 usen exactamente la misma cadena.

| Etapa | Opciones evaluadas | Por qué |
|---|---|---|
| Normalización de contraste | ninguna · expansión p1–p99 · ecualización global · CLAHE | bajo contraste en tableros y muros; la ecualización global amplifica la rugosidad |
| Suavizado | ninguno · gaussiano σ = 1 · gaussiano σ = 2 · mediana 3×3 | la rugosidad es ruido de alta frecuencia |
| Realce de la grieta | corrección de fondo · black-hat con disco · black-hat + apertura lineal en 8 orientaciones | la grieta es oscura, delgada, conectada y orientada |

**El realce lineal, paso a paso**
1. **Black-hat** con un disco de 15 px: `cierre(I) − I`. Deja solo las estructuras oscuras delgadas y quita la iluminación de fondo.
2. **Apertura con un segmento** de 15 px en la orientación θ: sobrevive solo lo que tiene esa longitud en esa dirección. Una grieta sobrevive; un poro o un grano desaparece.
3. **Máximo sobre 8 orientaciones:** la grieta sobrevive sin importar su dirección.

El resultado es un mapa donde la grieta queda brillante y la rugosidad se apaga."""
C[16] = r"""## 5. Experimento factorial para elegir la cadena

### 5.1 Diseño

- **Factores:** normalización (5 niveles) × suavizado (4) × realce (3) = 60 configuraciones.
- **Respuesta:** cada imagen se resume con el percentil 99,5 del mapa de realce. Con ese puntaje se calcula el AUC-ROC entre C y U (0,5 es azar y 1 es separación perfecta). No depende de un umbral ni del desbalance.
- **Bloques:** el AUC se calcula por pliegue × superficie (15 bloques), así cada configuración tiene 15 réplicas.

Es la misma prueba de separabilidad del notebook 001, aplicada ahora a la cadena completa."""
C[19] = r"""### 5.2 ANOVA del experimento: ¿qué etapa importa más?

Se ajusta un modelo lineal al AUC:

`AUC ~ normalización + suavizado + realce + normalización:realce + suavizado:realce + normalización:suavizado + superficie + superficie:realce + pliegue`

El η² parcial de cada término dice qué parte de la variabilidad del AUC explica. Una interacción superficie:realce significativa indicaría que la mejor forma de realzar depende de la superficie."""
C[23] = r"""### 5.3 Comparación de las mejores configuraciones: Friedman y Nemenyi

Se toman las 10 configuraciones de mayor AUC y la del notebook 001 (`ninguna|gauss2|fondo`) como referencia. La prueba de Friedman compara sus rangos en los 15 bloques. Si hay diferencias, la diferencia crítica de Nemenyi indica qué pares se distinguen. Entre configuraciones equivalentes se prefiere la más simple.

Además, Wilcoxon pareado por bloque (con Holm) compara la mejor contra cada una de las demás."""
C[26] = r"""### 5.4 Elección: no inferioridad y parsimonia

Que Nemenyi no distinga dos configuraciones no significa que sean iguales. Se usa una prueba de no inferioridad con margen δ = 0,01 de AUC: una configuración es aceptable si no es peor que la mejor en más de 0,01. Entre las aceptables se elige la más simple, con este orden de costo: normalización `ninguna < percentiles < ecualizacion < clahe2 = clahe4`; suavizado `ninguno < gauss1 = mediana3 < gauss2`; realce `fondo < blackhat < blackhat_lineal`.

Luego se prueba la longitud L del segmento (11, 15, 21, 31 px). Un L corto confunde poros alargados con grietas; uno largo borra grietas cortas o curvas."""
C[29] = r"""## 6. Umbral de la máscara

En el notebook 001 se vio que Otsu siempre parte la imagen en dos. Aquí se fija un umbral T único para todas las imágenes. Para cada T de una rejilla se calcula la longitud de la componente mayor de la máscara y su AUC por bloque. Se elige el T con mayor AUC medio y se contrasta con Friedman.

Para cada T se reporta también la tasa de falsa alarma por píxel en las imágenes sin grieta."""
C[32] = r"""## 7. ¿El preprocesamiento reduce la variabilidad de adquisición?

Un buen preprocesamiento debe quitar la variabilidad que no tiene que ver con la grieta (iluminación, exposición, tipo de concreto). Se mide antes y después de la normalización y el suavizado elegidos:

1. **ICC por foto** del brillo medio y del rango p5–p95.
2. **η² parcial de la superficie** (ANOVA superficie × clase).
3. **Brown-Forsythe** entre fotos.

Si el ICC y el η² de la superficie bajan, el clasificador debería generalizar mejor entre superficies."""
C[35] = r"""## 8. Grietas vs. juntas: la foto W7069

En el notebook 001 quedó pendiente cómo no confundir grietas con juntas del concreto, por ejemplo en la foto W7069. Esa foto de muro tiene una junta horizontal de construcción: una línea oscura, delgada y conectada, igual que una grieta, pero la mayoría de sus recortes están etiquetados U.

Se reconstruye la foto a partir de sus 252 recortes (rejilla de 18 × 14) y se compara el realce con la etiqueta. Luego se miden dos propiedades que distinguen una junta de una grieta:

- **Rectitud:** razón entre el autovalor menor y el mayor de la covarianza de los píxeles de la componente. Una junta es casi una recta (razón ≈ 0); una grieta serpentea.
- **Alineación con los ejes:** las juntas son horizontales o verticales; las grietas no tienen orientación preferida.

Estas dos medidas se agregan a las características del notebook 003."""
C[39] = r"""**Lectura.** En la foto W7069 los recortes de la junta tienen componentes más rectas y alineadas con el eje horizontal que las grietas. En todo el conjunto, un δ de Cliff negativo de la alineación indica que las componentes de C están menos alineadas con los ejes que las de U. Por eso el notebook 003 incluye rectitud, alineación y tortuosidad como características, y el 005 revisa si los falsos positivos son juntas."""
C[40] = r"""## 9. Resolución de entrada para la CNN

Se reduce la imagen normalizada a 128, 96 y 64 px (interpolación por área), se realza con un segmento proporcional al tamaño y se calcula el AUC por bloque. Se elige la resolución más pequeña cuyo AUC no sea significativamente menor que el de 256 px (Wilcoxon pareado, Holm)."""
C[42] = r"""## 10. Artefactos guardados

| Archivo | Contenido | Lo usa |
|---|---|---|
| `salidas/particion.csv` | un recorte por fila: archivo, superficie, clase, id_foto, `particion`, `fold_cv`, `particion_aleatoria` | 003, 004, 005 |
| `salidas/parametros_preprocesamiento.json` | configuración elegida, L, umbral T, tamaño de la CNN | 003, 004 |
| `salidas/preprocesamiento/*.csv` | resultados del experimento, ANOVA, Friedman, variabilidad | informe |
| `lib_grietas/preprocesamiento.py` | funciones de la cadena | 003, 004, 005 |"""
C[44] = r"""## 11. Conclusiones del preprocesamiento

> Valores de una corrida de verificación con la misma semilla; hay que confirmarlos al ejecutar.

1. **Partición.** 80 % / 20 % de las fotos ([183] / [47]), sin fotos compartidas y con composición equivalente (χ² p ≈ [0,30], V ≈ [0,01]). Cinco pliegues por foto para validación cruzada.
2. **La etapa que más pesa es la normalización** (η² ≈ [0,33]), seguida del realce (≈ [0,24]). El suavizado casi no importa (p ≈ [0,17]). Hay interacciones, así que no hay una receta universal.
3. **CLAHE y la ecualización global empeoran la separabilidad** frente a la expansión p1–p99 (ΔAUC ≈ [−0,05]) porque amplifican la rugosidad tanto como la grieta. Es contrario a lo que se esperaba en la propuesta y vale la pena discutirlo en el informe.
4. **El realce lineal es el mejor de los tres.** La cadena elegida es expansión p1–p99 → mediana 3×3 → black-hat lineal, con L = [21] px (Friedman p ≈ [0,005]).
5. **Umbral de la máscara:** T = [95] niveles, con falsa alarma de [0,5 %] de los píxeles en imágenes sanas; AUC de la longitud de la componente mayor ≈ [0,73].
6. **Juntas (W7069).** Las componentes de la junta están casi perfectamente alineadas con el eje (≈ [0,94] frente a [0,17] en grietas). En todo el conjunto la rectitud separa C de U, pero la alineación solo ayuda en pavimento.
7. **Resolución.** Reducir a 128 o 96 px no pierde separabilidad (p ≈ [0,66]); a 64 px sí (ΔAUC ≈ [−0,03], p ≈ [0,03]). La CNN usa [96] px.
8. **Variabilidad de adquisición.** Comparar en la tabla de la sección 7 el ICC y el η² de superficie antes y después, y escribir si la cadena reduce la dependencia de la foto y de la superficie."""
REFS = r"""## Referencias

- Material del curso Visión por Computador 2026-2S: clases 1, 2, 3 y 6, talleres de preprocesamiento, segmentación y modelos supervisados, rúbrica del trabajo final y propuestas 3 y 4.
- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. Journal of Machine Learning Research, 7.
- Montgomery, D. C. Design and Analysis of Experiments. Wiley."""
