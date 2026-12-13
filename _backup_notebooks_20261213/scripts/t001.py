NB = "001_exploracion_clases_1_2.ipynb"
C = {}
C[0] = """# 001 · Exploración inicial de SDNET2018 (grietas en concreto)

Visión por Computador 2026-2S. Trabajo final: grietas en concreto para inspección de infraestructura.

Este notebook hace la exploración inicial del dataset. Recorre las etapas de un sistema de visión (adquisición, procesamiento, segmentación y un primer paso de reconocimiento) y termina con un análisis estadístico de la variabilidad.

**Mapa del notebook**

| # | Sección | Etapa |
|---|---|---|
| 0 | Configuración | |
| 1 | Descripción del dataset (origen, composición, distribución, limitantes) | Adquisición |
| 2 | La imagen digital: matriz, resolución, bits, integridad | Adquisición |
| 3 | Inspección visual y problemas de la visión artificial | |
| 4 | Muestreo y cuantización | |
| 5 | Color: RGB, HSV, Lab | |
| 6 | Histogramas y estadísticas por clase y superficie | Procesamiento |
| 7 | Transformaciones del histograma: expansión, ecualización, CLAHE | Procesamiento |
| 8 | Transformaciones lineales y no lineales (gamma) | Procesamiento |
| 9 | Operaciones entre imágenes: promedio, corrección de fondo, división, mezcla | Procesamiento |
| 10 | Convolución, bordes de la imagen, ruido y filtros | Procesamiento |
| 11 | Transformaciones geométricas e interpolación | Procesamiento |
| 12 | Segmentación por umbralización | Segmentación |
| 13 | Detección de puntos, líneas y bordes (Sobel, Prewitt, Frei-Chen, Scharr, Canny) | Segmentación |
| 14 | Segmentación por regiones y operaciones lógicas | Segmentación |
| 15 | Primer vistazo al reconocimiento de patrones | Reconocimiento |
| 16 | Análisis estadístico de la variabilidad | Descripción del dataset |
| 17 | Conclusiones y decisiones para las siguientes etapas | |"""
C[1] = """## 0. Configuración

Se usan `cv2`, `numpy` y `matplotlib`, y `pandas` para tabular estadísticas. La función `img_read` lee las imágenes y `show_images` las muestra. OpenCV lee en BGR, por eso se convierte a RGB antes de mostrar."""
C[4] = """## 1. Descripción del dataset

### 1.1 Origen y contexto

- **Origen:** Utah State University (M. Maguire, S. Dorafshan, R. J. Thomas), publicado en 2018 y disponible en Kaggle. Ver `ReadMe_SDNET2018 .txt`.
- **Adquisición:** cámara Nikon de 16 MP. Se tomaron 230 fotos (54 tableros de puente, 72 muros, 104 pavimentos) y cada una se recortó en subimágenes de 256 × 256 px.
- **Etiqueta:** cada subimagen es C (con grieta) o U (sin grieta). Las grietas van de 0,06 mm a 25 mm e incluyen a propósito sombras, rugosidad, escamado, bordes, agujeros y escombros.

Esta sección cubre el criterio de la rúbrica sobre origen, contexto, composición, cantidad, distribución y limitantes del dataset."""
C[5] = """### 1.2 Inventario completo: cantidad y distribución

Se recorre la carpeta leyendo solo los nombres de archivo, así que es rápido. El nombre tiene la forma `IDFOTO-INDICE.jpg`: el número antes del guion identifica la foto original de 16 MP. Se guarda porque se necesita para dividir los datos sin fuga de información (sección 1.3)."""
C[9] = """### 1.3 Fotos originales: el riesgo de fuga de información

Cada foto aporta recortes a las dos clases. Si se reparte al azar, recortes vecinos de la misma foto quedan en entrenamiento y en prueba, y las métricas salen infladas. La celda cuenta las fotos originales y cuántas aportan a ambas clases."""
C[11] = """### 1.4 Muestra estratificada para el resto del análisis

No hace falta procesar las 56 mil imágenes para explorar. Se toman `N_MUESTRA` imágenes por cada combinación superficie × clase, para que la clase con grieta quede igual de representada que la clase sin grieta."""
C[14] = """## 2. La imagen digital

### 2.1 Una imagen es una matriz f(x, y)

Una imagen digital es una función f(x, y) cuyo valor en cada píxel es la intensidad de luz, y se guarda como una matriz. Las imágenes a color tienen tres canales (R, G, B) de 8 bits cada uno.

Abajo se imprime un trozo de 6 × 6 de una imagen con grieta en gris. Los valores más bajos (más oscuros) son la grieta."""
C[16] = """### 2.2 Resolución espacial, resolución en amplitud y espacio en memoria

- **Resolución espacial:** número de píxeles, aquí 256 × 256.
- **Resolución en amplitud:** bits por píxel, aquí 8 bits por canal.
- **Espacio sin comprimir:** `b = N × M × m × C` bits.

Se comprueba que todas las imágenes de la muestra tengan el mismo tamaño, tipo y número de canales, y que ninguna esté corrupta. También se compara el tamaño teórico con el tamaño real del JPG."""
C[18] = """## 3. Inspección visual y los problemas de la visión artificial

Para una máquina es difícil "ver" por los cambios de iluminación, escala, deformación, oclusión y por la dificultad de distinguir objetos por textura y forma. En SDNET2018 se esperan estos casos:

| Problema | Cómo aparece en grietas |
|---|---|
| Iluminación | sombras, zonas quemadas, fotos de días distintos |
| Escala | grietas de 0,06 mm a 25 mm |
| Deformación | grietas rectas, ramificadas, en mapa |
| Oclusión | escombros, hojas, manchas encima de la grieta |
| Textura | rugosidad del pavimento parecida a una grieta fina |
| Forma | juntas de construcción y bordes: líneas que no son grietas |"""
C[20] = """**Para anotar después de ver las grillas:** ¿qué tan visibles son las grietas en cada superficie? ¿Hay imágenes sin grieta con líneas oscuras (juntas, bordes, sombras)? ¿Hay grietas tan finas que cuesta verlas? Esos casos serán después los falsos positivos y falsos negativos."""
C[21] = """## 4. Muestreo y cuantización: ¿cuánta resolución necesita una grieta?

Si después se reducen las imágenes (por ejemplo, para la CNN), ¿la grieta sobrevive? Una grieta de 1 o 2 px de ancho puede desaparecer al bajar a 64 × 64. Aquí se prueba con varios tamaños y niveles de gris."""
C[23] = """## 5. Color: ¿aporta información para detectar grietas?

El color se puede describir con modelos como RGB (orientado a cámaras y pantallas) o HSV y Lab (más cercanos a la percepción). Se separan los canales R, G, B, HSV y Lab de una imagen con grieta y se miran sus histogramas para ver qué canal separa mejor la grieta."""
C[25] = """### 5.1 Medida cuantitativa del color por superficie y clase

Se calcula sobre la muestra la saturación media (canal S de HSV) y la diferencia media |R−B|. Si ambas son bajas, la imagen es casi gris y trabajar en escala de grises no pierde información."""
C[27] = """**Lectura esperada:** en tableros y muros la saturación es muy baja (concreto casi gris). En pavimento es mayor, pero parecida entre C y U. Si la tabla lo confirma, el color no separa las clases y se trabaja en escala de grises."""
C[28] = """## 6. Histogramas y estadísticas

El histograma es la distribución de los niveles de gris. Ayuda a entender la imagen: cargado a la izquierda indica una imagen oscura, a la derecha una imagen clara y estrecho indica bajo contraste. Abajo se calcula a mano y se compara con OpenCV."""
C[30] = """### 6.1 Histograma promedio por clase y superficie

Si los histogramas promedio de C y U se superponen casi por completo, las estadísticas globales de intensidad no bastan para detectar una grieta, porque la grieta ocupa muy pocos píxeles."""
C[33] = """**Cómo leerlo:**
- Un rango p5–p95 estrecho (unos 30 niveles en tableros y muros) indica bajo contraste. Por eso conviene expandir o ecualizar el histograma (sección 7).
- Si la media de C y U es casi igual, el brillo global no separa las clases.
- Una desviación estándar algo mayor en C indica que las grietas añaden variación local, que se aprovecha con bordes (sección 13)."""
C[35] = """## 7. Transformaciones del histograma

### 7.1 Expansión (normalización) del histograma

Lleva el rango [m, M] de la imagen a [0, 255] con `f(x) = (x − m)·255 / (M − m)`. Un solo píxel extremo puede arruinar el ajuste, por eso se usan los percentiles 5 y 95 en lugar del mínimo y el máximo. Con un rango útil de unos 30 niveles, expandir hace visibles las grietas finas."""
C[37] = """### 7.2 Ecualización del histograma y CLAHE

La ecualización busca un histograma uniforme usando la distribución acumulada: `s = 255·CDF(r)`. Se implementa a mano y se compara con `cv2.equalizeHist`.

En grietas, la ecualización global amplifica también la rugosidad. Por eso se prueba CLAHE, que ecualiza por bloques y limita el contraste. Se muestra el mismo parche con y sin ecualización, como pide la propuesta."""
C[39] = """## 8. Transformaciones puntuales lineales y no lineales

### 8.1 Lineales: G(x, y) = a·I(x, y) + b

- `b > 0` aclara y `b < 0` oscurece.
- `a > 1` aumenta el contraste y `0 < a < 1` lo reduce.
- **Negativo** (`G = 255 − I`): la grieta oscura pasa a ser una línea brillante.
- **Saturación:** los valores fuera de [0, 255] se deben recortar. En NumPy con `uint8` no se recortan sino que dan la vuelta (overflow); `cv2.add` sí recorta."""
C[41] = """### 8.2 No lineales: corrección gamma y curvas tonales

`f(x) = a·x^γ` con x normalizado a [0, 1]. Con γ < 1 la imagen se aclara y con γ > 1 se oscurece, lo que realza las grietas oscuras. También se muestran las curvas de parábola y raíz."""
C[43] = """## 9. Operaciones binarias entre imágenes

Operaciones píxel a píxel entre dos imágenes que sirven aquí:

1. **Promedio:** reduce el ruido. La imagen media de la clase C muestra si la grieta tiene una posición fija o no.
2. **Resta del fondo:** `imagen − fondo` quita las variaciones lentas de iluminación (sombras) y deja los detalles finos como la grieta.
3. **División:** `imagen / fondo` normaliza la iluminación.
4. **Suma ponderada** `α·A + (1 − α)·B`: para superponer resultados sobre la imagen."""
C[46] = """## 10. Convolución, tratamiento de bordes, ruido y filtrado espacial

### 10.1 La convolución a mano

`I'(x, y) = Σ Σ I(x+u, y+v)·H(u, v)` es la base de los filtros. Se implementa con ciclos y se compara con `cv2.filter2D`.

Nota: con el kernel [[1,2,1],[2,3,2],[1,2,1]]/15 sobre la esquina superior izquierda del ejemplo, la suma da 1239/15 ≈ 82,6."""
C[48] = """### 10.2 ¿Qué hacer en los bordes de la imagen?

En el borde faltan vecinos. Se puede rellenar con ceros, replicar el borde, envolver o recortar. Si una grieta toca el borde, rellenar con ceros crea un borde falso, así que es mejor usar `BORDER_REFLECT` o `BORDER_REPLICATE`."""
C[50] = """### 10.3 Ruido: simularlo y medirlo

Se simula ruido gaussiano y de sal y pimienta para:
1. Ver qué filtro recupera mejor la grieta ante cada ruido.
2. Medir la rugosidad de cada superficie: la diferencia entre la imagen y su mediana 3×3 aproxima el ruido de alta frecuencia, que compite con la grieta."""
C[52] = """### 10.4 Filtros de suavizado: media, gaussiano, mediana, máximo y mínimo

- **Media:** promedia la vecindad. Es sensible a valores extremos. Se incluye también la versión direccional.
- **Gaussiano:** pesos que bajan con la distancia, controlados por σ. Se usa antes del gradiente para no amplificar la rugosidad.
- **Mediana:** quita el ruido de sal y pimienta y conserva los bordes.
- **Mínimo y máximo:** el mínimo ensancha la grieta y el máximo la borra. Equivalen a erosión y dilatación en gris."""
C[54] = """## 11. Transformaciones geométricas e interpolación

Estas transformaciones cambian la posición de los píxeles sin cambiar sus valores (traslación, reflexión, rotación, escala). Sirven para dos cosas:

1. **Aumento de datos:** una grieta rotada o reflejada sigue siendo una grieta, así que es una forma barata de tener más ejemplos de la clase minoritaria.
2. **Elegir la interpolación al redimensionar:** vecino más cercano, bilineal o bicúbica cambian cómo se ve una grieta de 1 o 2 px."""
C[56] = """## 12. Segmentación por umbralización

La umbralización convierte la imagen en binaria: 0 si `I ≤ U` y 255 si `I > U`. Funciona bien cuando hay un objeto sobre un fondo uniforme. Se prueban cuatro variantes:

1. Umbral manual.
2. Multiumbral.
3. Umbral automático iterativo y Otsu.
4. Umbral adaptativo, para iluminación no uniforme.

Como la grieta es más oscura que el fondo, se usa `THRESH_BINARY_INV` para que la grieta quede en blanco."""
C[59] = """**Hallazgo:** Otsu y el método iterativo siempre parten la imagen en dos, aunque no haya grieta, y en la imagen sin grieta aparecen manchas blancas. El histograma de un parche de concreto suele tener un solo pico porque la grieta ocupa muy pocos píxeles. La umbralización sola no clasifica, pero sirve como paso previo para medir el área y la forma de lo segmentado."""
C[60] = """## 13. Detección de discontinuidades: puntos, líneas y bordes

Una grieta es una línea delgada y conectada, así que esta es una de las secciones más importantes. La idea, como dice la propuesta, es usar los bordes como señal y no como resultado final.

### 13.1 Puntos (Laplaciano) y líneas (máscaras direccionales)
- **Laplaciano** `[[-1,-1,-1],[-1,8,-1],[-1,-1,-1]]`: responde a puntos aislados y da 0 en zonas homogéneas.
- **Máscaras de línea** horizontal, vertical, +45° y −45°: se toma el máximo de las cuatro y se aplica un umbral T."""
C[62] = """### 13.2 Primera derivada y operadores de gradiente

La derivada discreta es `f'(x) ≈ f(x+1) − f(x)`. Los operadores Sobel, Prewitt, Frei-Chen y Scharr la combinan con suavizado. La magnitud del gradiente es `|Gx| + |Gy|` y la orientación `arctan(Gy/Gx)`. La orientación interesa porque una grieta tiene una dirección dominante y la rugosidad no."""
C[64] = """### 13.3 Detector de Canny

Canny tiene tres pasos: gradiente sobre la imagen suavizada, supresión no máxima (bordes de 1 px) e histéresis con dos umbrales. Un σ grande detecta bordes grandes y uno pequeño detecta detalles finos, que es justo el compromiso entre ver grietas finas y no ver la rugosidad.

La función `canny` de abajo expande el histograma antes de suavizar (sección 7.1); pruebe `expandir=False` para ver la diferencia. También se calcula la densidad de bordes (fracción de píxeles marcados)."""
C[66] = """### 13.4 Densidad de bordes en toda la muestra

¿La densidad de bordes de Canny separa C de U en cada superficie? Es la primera característica candidata para la etapa de extracción."""
C[68] = """## 14. Segmentación basada en regiones y operaciones lógicas

La segmentación por regiones agrupa píxeles conectados y parecidos. Se prueban crecimiento de regiones, división con quadtree, componentes conexas, morfología y watershed.

### 14.1 Crecimiento de regiones desde una semilla
Las semillas son el 0,3 % de píxeles más oscuros de la imagen suavizada. Se agregan vecinos 8-conectados con `|intensidad_vecino − intensidad_semilla| < T`, usando una cola (`deque`).

El resultado depende de las semillas: con T pequeño la región no crece y con T grande se sale de la grieta. Como la intensidad cambia a lo largo de la grieta, un criterio fijo le cuesta seguirla."""
C[70] = """### 14.2 División de regiones (quadtree)

Si un bloque no es homogéneo (tiene algún píxel más de T = 40 niveles por debajo de su mediana) se divide en cuatro, y así sucesivamente. Con grieta, los bloques pequeños se concentran sobre la grieta; sin grieta, la partición queda gruesa. El número de hojas es una medida simple de heterogeneidad."""
C[72] = """### 14.3 Componentes conexas, morfología y operaciones lógicas

Se limpia la máscara de Otsu con una apertura morfológica y se cuentan las regiones con `connectedComponentsWithStats`. De la componente más grande se mide la longitud y la relación de aspecto: una grieta da una componente larga y delgada, una mancha da una compacta.

Las operaciones AND, OR, XOR y NOT permiten combinar máscaras, por ejemplo quedarse con los bordes de Canny que además son oscuros."""
C[74] = """### 14.4 Watershed, GrabCut y contornos activos: ¿sirven aquí?

- **Watershed:** separa objetos que se tocan. Una grieta no es eso, así que tiende a partirla en trozos. Se prueba abajo, pero no aporta a la clasificación.
- **GrabCut:** necesita un rectángulo inicial alrededor del objeto, que no se tiene en un clasificador automático. Se descarta.
- **Contornos activos:** necesitan una curva inicial y están pensados para objetos cerrados. Una grieta es una curva abierta. Se descarta.

Dejar escrito por qué se descartan responde al criterio de metodología de la rúbrica."""
C[76] = """## 15. Primer vistazo al reconocimiento de patrones

Se sigue el ejemplo de mandarinas y naranjas: se mide una característica, se grafican los histogramas por clase, se traza una línea de decisión y se ve que mover el umbral cambia qué clase se equivoca. Luego se usan dos características a la vez.

Todavía no es el clasificador final. Es una prueba de qué características vale la pena llevar a la siguiente etapa."""
C[79] = """### 15.1 Línea de decisión y compromiso entre errores

Para la característica `F` se barre el umbral y se mide el % de imágenes con grieta detectadas y el % de imágenes sin grieta bien descartadas. No hay un umbral perfecto para las dos clases; en inspección suele ser peor no ver una grieta.

También se calcula la exactitud balanceada (promedio de ambos porcentajes), que es la métrica que pide la propuesta."""
C[82] = """### 15.2 Espacio de dos características

Se grafican dos características a la vez. Si C y U se separan mejor en 2D que con cada una por separado, vale la pena combinarlas en un clasificador."""
C[84] = """## 16. Análisis estadístico de la variabilidad

Una diferencia vista en una gráfica puede deberse al azar. Esta sección revisa las observaciones con pruebas estadísticas, para cada variable medida (brillo medio, contraste, densidad de Canny, longitud y aspecto de la componente mayor, hojas del quadtree y saturación):

| Pregunta | Herramienta | Subsección |
|---|---|---|
| ¿La proporción de grietas depende de la superficie? | χ², V de Cramér, IC de Wilson | 16.1 |
| ¿Qué tan precisas son las medias y dispersiones? | IC 95 % por bootstrap | 16.2 |
| ¿Se cumplen normalidad y homocedasticidad? | Shapiro-Wilk, D'Agostino, Levene, Brown-Forsythe, Q-Q | 16.3 |
| ¿Cuánto explican superficie, clase y su interacción? | ANOVA factorial 3 × 2 con η² y ω² | 16.4 |
| ¿En qué superficie separa cada variable a C de U? | Welch, Mann-Whitney, δ de Cliff, Tukey, Holm | 16.5 |
| ¿Las grietas cambian también la dispersión? | Brown-Forsythe C vs U | 16.6 |
| ¿Cuánta variabilidad viene de la foto original? | Modelo mixto, ICC | 16.7 |
| ¿Alcanzan 300 imágenes por grupo? | Análisis de potencia | 16.8 |

**Diseño.** Superficie (3 niveles) × clase (2 niveles), con 300 recortes por grupo. Además está la foto original (`id_foto`), que no se controló al muestrear y se mide en 16.7.

**Convenciones.** α = 0,05. Con muchas pruebas a la vez los p-valores se ajustan con Holm. Junto a cada p-valor se da un tamaño de efecto. Las funciones están en `lib_grietas/estadistica.py`."""
C[89] = """### 16.1 ¿La prevalencia de grietas depende de la superficie?

Se aplica el χ² de independencia sobre el inventario completo y se mide la fuerza de la asociación con la V de Cramér. Cada proporción lleva su IC de Wilson.

Como los recortes no son independientes (salen de 230 fotos), también se calcula un IC remuestreando fotos completas. Si es mucho más ancho, la información real es menor de lo que sugieren los 56 mil recortes."""
C[91] = """**Lectura.** La prevalencia de grietas no es igual en las tres superficies, y la V de Cramér indica qué tan fuerte es la diferencia (≈ 0,1 débil, ≈ 0,3 moderada). Por eso la partición debe estratificar por superficie y clase, y las métricas se reportan también por superficie.

El IC por fotos es varias veces más ancho que el IC por recortes: el tamaño de muestra efectivo está más cerca de 230 fotos que de 56 092 recortes."""
C[92] = """### 16.2 Estadísticos descriptivos con intervalos de confianza

Se juntan en `var_df` las variables medidas sobre la muestra. Para cada grupo superficie × clase se reporta media, mediana y desviación estándar con IC 95 % por bootstrap (2 000 remuestreos), y el coeficiente de variación (desviación / media)."""
C[96] = """### 16.3 Supuestos del ANOVA

El ANOVA supone independencia, normalidad de los residuos y varianzas iguales.

- **Independencia:** se viola en parte porque varios recortes salen de la misma foto (ver 16.7).
- **Normalidad:** Shapiro-Wilk, D'Agostino-Pearson y gráficas Q-Q. Con n = 300 la gráfica Q-Q pesa más que el p-valor.
- **Varianzas iguales:** Levene y Brown-Forsythe.

Si fallan los supuestos, en 16.4 el ANOVA se repite con errores robustos (HC3) y sobre rangos. Si los tres coinciden, la conclusión es confiable."""
C[99] = """### 16.4 ANOVA factorial superficie × clase

Para cada variable *y* se ajusta el modelo

$$y_{ijk} = \\mu + \\alpha_i\\,(\\text{superficie}) + \\beta_j\\,(\\text{clase}) + (\\alpha\\beta)_{ij} + \\varepsilon_{ijk}$$

con suma de cuadrados tipo II.

- **η² parcial:** fracción de la variabilidad que explica cada efecto (≈ 0,01 pequeño, ≈ 0,06 mediano, ≥ 0,14 grande).
- **ω² parcial:** versión menos sesgada de η².
- **Interacción significativa:** la diferencia entre C y U cambia según la superficie, así que un mismo umbral no sirve para las tres.

Una buena característica tiene η² de clase alto. Si la superficie pesa más que la clase, la característica mide el tipo de concreto y no la grieta."""
C[104] = """### 16.5 Comparaciones C vs U dentro de cada superficie

Para cada superficie y variable:

- **t de Welch** y **U de Mann-Whitney**.
- **δ de Cliff** con IC: va de −1 a 1 y equivale a un AUC = (δ + 1)/2. Mide directamente qué tanto separa la variable.
- **g de Hedges:** diferencia de medias en desviaciones estándar.
- Los 21 p-valores (7 variables × 3 superficies) se ajustan con Holm (columnas `_aj`).

Después, Tukey HSD compara los seis grupos superficie × clase entre sí."""
C[108] = """### 16.6 ¿La grieta cambia también la dispersión?

Además de cambiar el nivel de una característica, una grieta puede hacerla más variable (hay grietas finas, anchas, rectas y ramificadas). Se comparan las varianzas de C y U con Brown-Forsythe y la razón de desviaciones con IC por bootstrap."""
C[110] = """### 16.7 Componentes de varianza: el peso de la foto original

Los recortes de una misma foto comparten iluminación, cámara y textura. Se mide con un modelo lineal mixto:

$$y = \\text{superficie} \\times \\text{clase} \\;+\\; u_{\\text{foto}} + \\varepsilon,\\qquad u_{\\text{foto}} \\sim N(0, \\sigma^2_{\\text{foto}}),\\; \\varepsilon \\sim N(0, \\sigma^2_{\\varepsilon})$$

El ICC = σ²_foto / (σ²_foto + σ²_ε) es la parte de la variabilidad que se explica solo por venir de la misma foto. Si es alto (> 0,1–0,2):

1. Una partición aleatoria por recorte pone casi duplicados en entrenamiento y prueba, y las métricas salen infladas. Hay que partir por foto.
2. Las pruebas que tratan los recortes como independientes son optimistas. El factor de diseño DEFF = 1 + (m − 1)·ICC dice cuánto se infla la varianza, y n/DEFF es el tamaño de muestra efectivo."""
C[112] = """### 16.8 Potencia: ¿alcanzan 300 imágenes por grupo?

La potencia es la probabilidad de detectar un efecto que sí existe. Con prueba t, α ajustado por Bonferroni y potencia 0,8 se calcula:

1. El efecto mínimo detectable con 300 vs 300 imágenes y con el n efectivo de 16.7.
2. El n por grupo necesario para detectar el efecto observado. Si es mayor que 300, un resultado no significativo puede deberse a falta de muestra."""
C[115] = """### 16.9 Síntesis del análisis de variabilidad

> Los valores entre corchetes salieron de una corrida de verificación con la misma semilla; hay que confirmarlos al ejecutar.

1. **Prevalencia.** Depende de la superficie (χ² ≈ [896], p < 0,001), aunque la asociación es débil (V ≈ [0,13]): muros [21 %], tableros [15 %], pavimento [11 %]. El IC por fotos es [2,4 a 5,4] veces más ancho que el IC por recortes.
2. **Supuestos.** La normalidad se rechaza en casi todos los grupos y las varianzas no son iguales. El ANOVA robusto y por rangos coincide con el clásico en [18 de 21] efectos.
3. **Qué explica la variabilidad.** La superficie domina el brillo, el contraste, las hojas del quadtree y la saturación (η² ≈ [0,22–0,44]). La clase explica mucho menos: lo más alto es la longitud de la componente mayor (η² ≈ [0,17]) y la densidad de Canny (≈ [0,08]). La mayoría de las medidas globales describen el tipo de concreto, no la grieta.
4. **Interacciones.** Hay interacción superficie × clase en la densidad de Canny (η² ≈ [0,05]) y en otras variables. Esto anticipa que un modelo entrenado en una superficie funcionará peor en otra (notebook 005).
5. **Tamaños de efecto.** Solo la longitud de la componente mayor separa de forma mediana a grande en las tres superficies (AUC ≈ [0,70–0,80]). La saturación no cambia entre C y U en muros ni en pavimento, lo que confirma trabajar en gris.
6. **Dispersión.** Las grietas aumentan la variabilidad de la longitud y el aspecto de la componente mayor ([2,5 a 3,6] veces, p < 0,001). La clase C es variada, así que conviene un clasificador flexible y no un umbral único.
7. **Peso de la foto.** El ICC va de ≈ [0,09] a ≈ [0,81]. El factor de diseño llega a [6,5]. La partición por foto es obligatoria.
8. **Potencia.** Con 300 por grupo se detectan efectos desde g ≈ [0,32], pero con el n efectivo (≈ [87]) el mínimo sube a g ≈ [0,60]."""
C[116] = """## 17. Conclusiones de la exploración y decisiones para las siguientes etapas

> Los valores entre corchetes vienen de una revisión previa con 300 imágenes por grupo; hay que confirmarlos al ejecutar.

**Descripción del dataset**
1. 56 092 imágenes RGB de 256 × 256 px, 8 bits por canal, sin archivos corruptos; unos 8–15 KB por JPG frente a 192 KB sin comprimir.
2. Desbalance fuerte y distinto por superficie: tableros ≈ 5,7 : 1, pavimento ≈ 8,3 : 1, muros ≈ 3,7 : 1. Por eso se usan exactitud balanceada y F1 de la clase C, y se trata el desbalance.
3. **Fuga de información:** casi todas las fotos aportan recortes a C y a U [54/54 tableros, 72/72 muros, 99/104 pavimentos]. La partición se hace por foto original.

**Imagen y color**
4. Tableros y muros son casi grises [saturación ≈ 4–16]; pavimento tiene algo más de color [≈ 28], pero igual en C y U. Se trabaja en escala de grises.
5. Bajo contraste: el rango p5–p95 ocupa [≈ 30 niveles] en tableros y muros. Conviene expandir el histograma o usar CLAHE antes de detectar bordes.
6. El brillo medio de C y U es casi igual; la desviación estándar es algo mayor en C.

**Procesamiento y segmentación**
7. La resta del fondo aísla la grieta de sombras e iluminación. En los filtros se usan bordes REFLECT.
8. El suavizado gaussiano antes del gradiente reduce la rugosidad.
9. La umbralización global siempre produce una región aunque no haya grieta: no sirve como clasificador, sí para medir forma.
10. Las máscaras de línea, el gradiente y Canny resaltan la grieta como una estructura delgada, conectada y orientada.
11. Watershed, GrabCut y contornos activos se descartan (sección 14.4).

**Siguiente etapa**
12. Características candidatas: densidad de bordes, longitud y aspecto de la componente mayor, desviación estándar y hojas del quadtree, más textura (GLCM) y orientación dominante. Ordenarlas con la tabla `ranking` de la sección 15.1.
13. Ninguna característica sola separa perfecto, así que se combinan varias en un clasificador.

### Resumen de técnicas y para qué sirvieron

| Técnica | Uso en la exploración |
|---|---|
| Repositorios y adquisición | Origen y contexto del dataset |
| Imagen digital, f(x,y), b = N·M·m·C | Verificar formato, integridad y memoria |
| Problemas de la visión artificial | Lista de dificultades visuales |
| Muestreo y cuantización | Cuánto se puede reducir sin perder la grieta |
| RGB, HSV, Lab | Decidir trabajar en gris |
| Histograma | Estadísticas por clase y superficie |
| Expansión, ecualización, CLAHE | Recuperar contraste de grietas finas |
| Transformaciones lineales, negativo, gamma | Realce; saturación y overflow |
| Promedio, resta de fondo, división, mezcla | Imagen media; corregir sombras |
| Convolución y bordes de la imagen | Base de los filtros; elegir REFLECT |
| Ruido gaussiano y sal y pimienta | Medir rugosidad, comparar filtros |
| Media, gaussiano, mediana, mín/máx | Suavizado previo al gradiente |
| Transformaciones geométricas e interpolación | Aumento de datos; redimensionar |
| Umbral manual, multi, iterativo, Otsu, adaptativo | Segmentar zonas oscuras y ver sus límites |
| Laplaciano y máscaras de línea | Realzar estructuras lineales |
| Sobel, Prewitt, Frei-Chen, Scharr, orientación | Gradiente y dirección de la grieta |
| Canny y densidad de bordes | Característica candidata |
| Crecimiento de regiones, quadtree | Segmentar la grieta; medir heterogeneidad |
| Componentes conexas, morfología, AND/OR/XOR/NOT | Longitud y aspecto de la grieta |
| Watershed, GrabCut, contornos activos | Evaluados y descartados |
| Histogramas por clase, línea de decisión, 2 características | Prueba de separabilidad |"""
REFS = """## Referencias

- Material del curso Visión por Computador 2026-2S: clases 1, 2 y 3, talleres de preprocesamiento (semana 1) y segmentación (semana 2), rúbrica del trabajo final y propuesta 3 (grietas en concreto).
- Maguire, M., Dorafshan, S. y Thomas, R. J. (2018). SDNET2018: A concrete crack image dataset for machine learning applications. Utah State University.
- Montgomery, D. C. Design and Analysis of Experiments. Wiley.
- Conover, W. J. e Iman, R. L. (1981). Rank transformations as a bridge between parametric and nonparametric statistics.
- Romano, J. et al. (2006). Appropriate statistics for ordinal level data (δ de Cliff).
- Holm, S. (1979). A simple sequentially rejective multiple test procedure.
- Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences."""
