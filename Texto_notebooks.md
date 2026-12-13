# Detección de grietas en concreto (SDNET2018): texto de los notebooks

Este documento reúne solo el texto de los notebooks del trabajo final, sin código ni salidas, en el orden en que se desarrolló el proyecto.

**Contenido**

1. Análisis exploratorio inicial (`eda/01_analisis_exploratorio.ipynb`)
2. 001 · Exploración del dataset (`homework/001_exploracion_clases_1_2.ipynb`)
3. 002 · Preprocesamiento y partición de los datos (`homework/002_preprocesamiento.ipynb`)
4. 003 · Extracción y selección de características (`homework/003_caracteristicas.ipynb`)
5. 004 · Modelado (`homework/004_modelado.ipynb` y `004_modelado_50epo.ipynb`)
6. 005 · Evaluación final en la prueba retenida (`homework/005_evaluacion.ipynb`)
7. 006 · Redes preentrenadas: ResNet y SAM (`homework/006_sam_resnet.ipynb`)
8. Anexo · Redes convolucionales, versión anterior (`homework/03_redes_CNN.ipynb`)
9. Referencias

Los valores entre corchetes, por ejemplo [0,13], salieron de una corrida de verificación y deben confirmarse con la ejecución final.

---

# 1. Análisis exploratorio inicial

**Objetivo del proyecto:** marcar qué parches de 256×256 de un tablero de puente, muro o pavimento contienen una grieta.

**Objetivo de este notebook:** conocer los datos antes de decidir la metodología.

Las características por imagen se calculan con `eda/sdnet_features.py` (unos 3 minutos para 56 092 imágenes). Si `eda/outputs/features.csv` existe, se reutiliza.

## 1.1 Carga e integridad

- Todas las imágenes son JPG de 256×256×3 y ninguna está corrupta, así que no hace falta redimensionar.
- 1 290 imágenes (sobre todo de tableros) son en realidad grises guardadas como RGB. El color no es una señal confiable, por lo que conviene trabajar en escala de grises o comprobar que el color no se vuelva un atajo del modelo.

## 1.2 Distribución de clases (desbalance)

Solo cerca del 15 % de los parches tiene grieta (aproximadamente 1:5,5). Un modelo que diga siempre "sin grieta" tendría cerca de 85 % de exactitud. Por eso la exactitud no sirve como métrica principal: se usan el F1 y el recall de la clase grieta, la exactitud balanceada y el AUC-PR, y se reporta la matriz de confusión.

## 1.3 Estructura por imagen original (riesgo de fuga de datos)

El nombre de archivo es `<id imagen original>-<índice del parche>.jpg`. Cada una de las 230 fotos (16 MP) se cortó en una rejilla de 18 columnas (comprobado midiendo la continuidad del borde entre parches vecinos). Es decir, los parches no son independientes: comparten iluminación, cámara y textura del concreto, y a veces la misma grieta continúa en el parche vecino.

- Se puede reconstruir la foto original y ver las etiquetas como un mapa: las grietas son estructuras continuas que cruzan varios parches.
- Si se parte entrenamiento y prueba al azar por parche, parches vecinos de la misma foto caen en ambos lados y el desempeño sale optimista. La partición debe hacerse por imagen original (`GroupKFold` o `StratifiedGroupKFold` con `groups=parent`), estratificando por superficie. En la sección 1.8 se mide este efecto.
- El mosaico del muro W7069 muestra muchos parches marcados como grieta donde la grieta apenas se ve a esta escala. La etiqueta parece generosa o ruidosa en algunas fotos y conviene revisarla a resolución completa.
- Algunos muros tienen parches con sufijo `_2` (50 archivos) y faltan índices. Hay que tenerlo en cuenta al reconstruir, pero no afecta la clasificación por parche.

## 1.4 Inspección visual

**Casos difíciles.** Con la respuesta black-hat (estructuras oscuras y delgadas) se buscan los extremos que confunden: parches sin grieta con mucha estructura oscura (juntas, bordes, huecos, sombras, escamado) y parches con grieta casi sin respuesta (grietas muy finas, de unos 0,06 mm).

En pavimento, los parches sin grieta con más estructura oscura son casi todos de pavimento estriado o peinado: líneas oscuras paralelas que imitan grietas y funcionan como un distractor sistemático. Del lado contrario aparecen grietas visibles en fotos oscuras o azuladas, donde el contraste absoluto es bajo, lo que justifica normalizar el contraste con CLAHE. También hay que buscar errores de etiqueta: parches marcados sin grieta que sí parecen tenerla en el borde y viceversa. Es un ruido inherente a cortar una foto en rejilla.

## 1.5 Histograma y color

- La diferencia entre clases no está en el histograma global, porque la grieta ocupa una fracción mínima de los 65 536 píxeles. Solo la cola oscura (`p01`) y la dispersión (`std`) cambian un poco.
- El pavimento tiene mucho más contraste y textura (agregado expuesto) que tableros y muros. Es el subconjunto más difícil, y la superficie domina las estadísticas más que la clase.
- La saturación media en tableros con grieta (4,3) es menor que sin grieta (6,6). No se debe a las fotos grises (hay más grises entre los "sin grieta": 7,9 % frente a 3,4 %), así que lo más probable es que dependa de qué fotos tienen más grietas (iluminación o balance de blancos), no de la grieta. Es un atajo espurio que un modelo con color podría aprender, y otro argumento para trabajar en gris.
- Los parches con grieta son en promedio más claros que los sin grieta en las tres superficies, otra señal de que las estadísticas globales reflejan la foto de origen más que la grieta.

## 1.6 Preprocesamiento y segmentación clásica

- **Otsu global** separa bien cuando la grieta es oscura sobre un fondo uniforme (muros, tableros), pero en pavimento umbraliza la textura del agregado.
- **Canny** responde a cualquier discontinuidad. En pavimento genera bordes en todo el parche, así que por sí solo no discrimina.
- Ninguna umbralización produce una máscara limpia: Otsu siempre parte la imagen en dos, haya o no grieta, así que en parches sin grieta binariza la textura. Lo mismo pasa con black-hat + Otsu.
- El mapa black-hat continuo (cierre menos original) sí resalta bien la grieta cuando es ancha, porque realza estructuras oscuras más delgadas que el elemento estructurante. Para usarlo hay que umbralizar con un valor fijo (no Otsu) y filtrar por la forma de las componentes conexas (longitud, elongación, excentricidad): una grieta es larga y delgada y el ruido de textura es pequeño y compacto.
- Las grietas finas de tableros y muros apenas se distinguen de la textura a esta escala. Probablemente es el límite del enfoque clásico.

## 1.7 ¿Qué características separan las clases?

Se grafican histogramas por clase de cada característica y se ordenan con el criterio de Fisher, `(μ₁ − μ₀)² / (σ₁² + σ₀²)`, por superficie.

- Las características globales simples se solapan mucho. El mejor criterio de Fisher es 0,34 (`dark_frac`, fracción de píxeles bajo el umbral de Otsu, en pavimento) y la mayoría está por debajo de 0,1.
- La característica útil cambia según la superficie: en pavimento ayudan `dark_frac`, `p01` y `std`; en muros, `p99` y `mean`. Al mezclar superficies el poder discriminante se diluye (por ejemplo, `std` pasa de 0,10 en pavimento a 0,00 global), lo que sugiere tratar la superficie de forma explícita. Para un enfoque clásico competitivo hacen falta descriptores de textura y forma locales: GLCM, LBP, HOG y medidas sobre las componentes conexas del mapa black-hat.

## 1.8 Línea base rápida y efecto de la partición

Dos clasificadores sobre las 11 características anteriores, evaluados con validación cruzada de 5 particiones de dos formas:

1. Aleatoria por parche (`StratifiedKFold`), lo que se haría por defecto.
2. Agrupada por imagen original (`StratifiedGroupKFold`, `groups=parent`), lo correcto.

No es el modelo del proyecto, sino una referencia mínima para dimensionar el problema.

- Referencia trivial: decir siempre "sin grieta" da una exactitud de 0,85 y F1 = 0. Un clasificador aleatorio da AUC-PR ≈ 0,15 (la prevalencia).
- **Fuga medida:** con Random Forest, pasar de partición aleatoria a agrupada baja el AUC-PR de 0,51 a 0,44 y el F1 de 0,48 a 0,44, y la varianza entre particiones sube. La regresión logística casi no cambia: el modelo más flexible es el que aprende rasgos propios de cada foto. Con una CNN se espera una brecha igual o mayor.
- La exactitud de Random Forest (0,79) es menor que la del clasificador trivial (0,85) aunque detecta más de la mitad de las grietas. Otra muestra de que la exactitud no sirve aquí.
- El techo bajo (F1 ≈ 0,44) confirma que hacen falta descriptores locales (textura, forma) o aprendizaje de características (CNN).

## 1.9 Estructura no supervisada: PCA + K-means

En el espacio de características simples, los grupos de K-means se parecen algo a las superficies (ARI ≈ 0,24) y nada a la presencia de grieta (ARI ≈ 0). Esto implica que:

1. Conviene tratar la superficie como variable del problema (un modelo por superficie o la superficie como entrada) y reportar siempre métricas por superficie.
2. K-means no sirve para detectar grietas directamente, pero ayuda en el análisis y muestra por qué hace falta supervisión.

## 1.10 Hallazgos y propuestas

**Hallazgos clave**

1. 56 092 parches de 256×256 de 230 fotos, sin archivos corruptos. Cerca del 2 % son grises guardados como RGB.
2. Desbalance de 15 % / 85 %, distinto por superficie (muros 21 %, tableros 15 %, pavimento 11 %). Métricas: F1 y recall de grieta, exactitud balanceada, AUC-PR y matriz de confusión.
3. Los parches no son independientes porque vienen de una rejilla de cada foto. La partición se hace por imagen original.
4. La superficie domina las estadísticas globales. El pavimento es el caso más difícil por la textura del agregado.
5. Las características globales separan poco (Fisher ≤ 0,34; línea base F1 ≈ 0,44 con partición correcta), y la característica útil depende de la superficie.
6. Hay atajos espurios posibles (color y brillo propios de cada foto) y distractores sistemáticos (pavimento estriado).
7. Hay ruido de etiqueta esperable (grietas en el borde del parche) y distractores (juntas, bordes, sombras, escamado).

**Propuesta de metodología**

| | Enfoque A: clásico | Enfoque B: CNN |
|---|---|---|
| Preprocesamiento | Gris + CLAHE + suavizado gaussiano | Gris o RGB normalizado, aumentos (rotación 90°, reflexiones, brillo y contraste) |
| Representación | Textura (GLCM, LBP), HOG, estadísticos de primer orden, forma de las componentes del mapa black-hat | Características aprendidas |
| Selección | Criterio de Fisher, selección hacia adelante, PCA | No aplica |
| Modelo | SVM, Random Forest, XGBoost | CNN pequeña desde cero frente a transferencia de aprendizaje (ResNet18 o MobileNet preentrenada) |
| Desbalance | `class_weight` y umbral ajustado en validación | Pérdida ponderada o muestreo balanceado |

**Protocolo común de evaluación**

- Conjunto de prueba fijo (cerca del 20 % de las imágenes originales, estratificado por superficie) que no se toca durante el desarrollo.
- Validación cruzada agrupada por imagen original en el 80 % restante.
- Métricas globales y por superficie, con un cuadro comparativo entre métodos.
- Análisis de errores con mosaicos reconstruidos, para ver dónde falla el modelo en la foto completa.

**Decisiones abiertas**

- ¿Un modelo único con la superficie como entrada, o un modelo por superficie?
- ¿Se usa el color o se fuerza la escala de grises?
- ¿Cuánto cómputo hay (CPU o GPU) para el enfoque B? Con CPU conviene usar transferencia de aprendizaje con capas congeladas o reducir la resolución.
- ¿Se submuestrea la clase mayoritaria para iterar más rápido en el enfoque A?

---

# 2. 001 · Exploración del dataset

Este notebook hace la exploración inicial de SDNET2018 para el proyecto de grietas en concreto para inspección de infraestructura. Recorre las etapas de un sistema de visión: adquisición, procesamiento, segmentación y un primer paso de reconocimiento, y termina con un análisis estadístico de la variabilidad.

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
| 17 | Conclusiones y decisiones para las siguientes etapas | |

## 2.0 Configuración

Se usan `cv2`, `numpy` y `matplotlib`, y `pandas` para tabular estadísticas. La función `img_read` lee las imágenes y `show_images` las muestra. OpenCV lee en BGR, por eso se convierte a RGB antes de mostrar.

## 2.1 Descripción del dataset

### Origen y contexto

SDNET2018 es un dataset público para entrenar sistemas de visión:

- **Origen:** Utah State University (M. Maguire, S. Dorafshan, R. J. Thomas), publicado en 2018 y disponible en Kaggle. Ver `ReadMe_SDNET2018 .txt`.
- **Adquisición:** cámara Nikon de 16 MP. Se tomaron 230 fotos (54 tableros de puente, 72 muros, 104 pavimentos) y cada una se recortó en subimágenes de 256 × 256 px.
- **Etiqueta:** cada subimagen es C (con grieta) o U (sin grieta). Las grietas van de 0,06 mm a 25 mm e incluyen obstrucciones a propósito: sombras, rugosidad, escamado, bordes, agujeros y escombros.

### Inventario: cantidad y distribución

Se recorre la carpeta sin abrir las imágenes (solo nombres), así que es rápido aunque haya 56 mil archivos. El nombre de archivo tiene la forma `IDFOTO-INDICE.jpg`: el número antes del guion identifica la foto original de 16 MP de la que salió el recorte. Se guarda porque importa para dividir los datos sin fuga de información.

### Fotos originales: el riesgo de fuga de información

Cada foto de 16 MP aporta recortes a las dos clases (la grieta pasa por unos recortes y no por otros). Si se reparte al azar, recortes vecinos de la misma foto, con la misma textura e iluminación, quedan en entrenamiento y en prueba, y las métricas salen infladas. Se cuentan las fotos originales y cuántas aportan a ambas clases.

### Muestra estratificada para el resto del análisis

No hace falta procesar 56 mil imágenes en cada sección para explorar. Se toma una muestra estratificada de `N_MUESTRA` imágenes por cada combinación superficie × clase, para que la clase minoritaria (con grieta) esté igual de representada que la mayoritaria.

## 2.2 La imagen digital

### Una imagen es una matriz f(x, y)

La imagen digital es una función bidimensional f(x, y) cuyo valor en cada píxel es la intensidad de luz, y se representa como una matriz. Las imágenes a color tienen tres canales (R, G, B) de 8 bits cada uno, es decir 24 bits y 16 777 216 colores posibles. Se lee una imagen con grieta y se imprime un trozo de 6 × 6 de su matriz en gris: los valores más bajos (más oscuros) son la grieta.

### Resolución espacial, resolución en amplitud y memoria

- **Resolución espacial** (muestreo): número de píxeles, aquí 256 × 256.
- **Resolución en amplitud** (cuantización): bits por píxel, aquí 8 bits por canal.
- **Espacio sin comprimir:** `b = N × M × m × C` bits.

Se comprueba sobre toda la muestra que todas las imágenes tengan el mismo tamaño, tipo y número de canales, y que ninguna esté corrupta (`cv2.imread` devuelve `None`). También se compara el tamaño teórico con el tamaño real del JPG para ver cuánto comprime el formato.

## 2.3 Inspección visual y problemas de la visión artificial

"Ver" es difícil para una máquina por los cambios de iluminación, escala, deformación, oclusión, movimiento, la distinción de objetos por textura y forma, y la pérdida de información al pasar de 3D a 2D. Antes de calcular nada conviene mirar muchas imágenes y anotar cuáles de esos problemas aparecen. En SDNET2018 se esperan:

| Problema | Cómo aparece en grietas |
|---|---|
| Iluminación | sombras, zonas quemadas, fotos de días distintos |
| Escala | grietas de 0,06 mm a 25 mm |
| Deformación | grietas rectas, ramificadas, en mapa |
| Oclusión | escombros, hojas, manchas encima de la grieta |
| Distinción por textura | rugosidad del pavimento parecida a una grieta fina |
| Distinción por forma | juntas de construcción y bordes: líneas que no son grietas |

Preguntas para anotar al ver las grillas: ¿qué tan visibles son las grietas en cada superficie? ¿Hay imágenes sin grieta con líneas oscuras (juntas, bordes, sombras)? ¿Hay grietas tan finas que cuesta verlas incluso a ojo? Esos casos son los que después darán falsos positivos y falsos negativos.

## 2.4 Muestreo y cuantización: ¿cuánta resolución necesita una grieta?

La resolución espacial depende de cuántos píxeles se usan y la de amplitud de cuántos niveles de gris. La pregunta práctica es: si después se reducen las imágenes (por ejemplo, para la CNN o para acelerar), ¿la grieta sobrevive? Una grieta de 1 o 2 px de ancho puede desaparecer al bajar a 64 × 64.

## 2.5 Color: ¿aporta información para detectar grietas?

El color se describe con modelos aditivos (RGB) y sustractivos (CMY), y con matiz (H), saturación (S) y brillo (V/L). Hay modelos orientados a cámaras y pantallas (RGB) y modelos más cercanos a la percepción (HSV, Lab). Se separan los canales R, G, B, HSV y Lab y se miran sus histogramas para decidir qué canal separa mejor la grieta.

### Medida cuantitativa del color por superficie y clase

Para no decidir con una sola imagen, se calcula sobre la muestra la saturación media (canal S de HSV) y la diferencia media entre canales |R−B|. Si ambas son bajas, la imagen es prácticamente gris y trabajar en escala de grises no pierde información, además de reducir a un tercio los datos.

**Lectura esperada:** en tableros y muros la saturación es muy baja (concreto casi gris). En pavimento es mayor por el asfalto y la suciedad, pero similar entre C y U. Si la tabla lo confirma, el color no separa las clases y se justifica trabajar en escala de grises (o con el canal L de Lab o V de HSV).

## 2.6 Histogramas y estadísticas

El histograma es la distribución de frecuencias de los niveles de gris y sirve para entender la imagen y decidir qué transformación aplicar: cargado a la izquierda indica una imagen oscura, a la derecha una imagen clara, estrecho indica bajo contraste y con extremos sin medios tonos indica alto contraste. Se implementa a mano y se compara con OpenCV.

### Histograma promedio por clase y superficie

Si los histogramas promedio de C y U se superponen casi por completo, las estadísticas globales de intensidad no bastan para distinguir una grieta, porque la grieta ocupa muy pocos píxeles del recorte.

**Cómo leerlo:**

- Un rango p5–p95 estrecho (unos 30 niveles de 256 en tableros y muros) indica bajo contraste. Es el argumento para expandir o ecualizar el histograma.
- Si la media de C y U es casi igual, el brillo global no separa las clases.
- Una desviación estándar algo mayor en C es la primera pista de que las grietas añaden variación local, algo que se aprovecha con bordes.

## 2.7 Transformaciones del histograma

### Expansión (normalización) del histograma

Lleva el rango [m, M] de la imagen a [0, 255] con `f(x) = (x − m)·255 / (M − m)`. Un único píxel muy claro u oscuro puede ser un máximo falso y arruinar el ajuste, por eso se usan los percentiles 5 y 95 en lugar del mínimo y el máximo. En grietas es clave: con un rango útil de unos 30 niveles, expandir hace visibles las grietas finas.

### Ecualización del histograma y CLAHE

La ecualización busca un histograma uniforme usando la función de distribución acumulada (CDF) como transformación: `s = 255·CDF(r)`. Se implementa a mano y se compara con `cv2.equalizeHist`.

Un histograma plano no siempre es el mejor: en grietas, la ecualización global amplifica también la rugosidad. Por eso se prueba CLAHE (ecualización adaptativa por regiones con límite de contraste), que aplica la misma idea por bloques. Se muestra el mismo parche con y sin ecualización.

## 2.8 Transformaciones puntuales lineales y no lineales

### Lineales: G(x, y) = a·I(x, y) + b

- `a = 1, b > 0` aclara (histograma a la derecha); `b < 0` oscurece.
- `a > 1` estira el histograma (más contraste); `0 < a < 1` lo encoge.
- **Negativo:** `G = 255 − I`. Convierte la grieta (oscura) en una línea brillante, que es como la esperan muchos operadores (umbral "mayor que", transformada de distancia, etc.).
- **Saturación:** si el resultado pasa de 255 o baja de 0 hay que recortar. En NumPy, con `uint8` no se recorta sino que da la vuelta (overflow). `cv2.add` sí recorta.

### No lineales: corrección gamma y curvas tonales

`f(x) = a·x^γ` con x normalizado a [0, 1]: γ < 1 aclara los tonos (abre las sombras) y γ > 1 oscurece (realza las grietas oscuras sobre fondo claro). Si se trabaja con valores entre 0 y 255 sin normalizar, el efecto se invierte, por eso se normaliza. También se muestran las curvas de parábola y raíz.

## 2.9 Operaciones entre imágenes

Las operaciones píxel a píxel entre dos imágenes (suma, resta, multiplicación y división) tienen aplicaciones útiles aquí:

1. **Promedio de imágenes:** reduce el ruido. Aplicado a muchas imágenes de una clase da la "imagen media" de la clase. Si la imagen media de C no muestra una grieta, la grieta no tiene posición fija y el clasificador necesita invariancia a traslación.
2. **Resta del fondo (corrección de sombreado):** `imagen − estimación del fondo` elimina variaciones lentas de iluminación (sombras) y deja los detalles finos, como la grieta.
3. **División:** `imagen / fondo` normaliza la iluminación de forma multiplicativa.
4. **Suma ponderada** `α·A + (1 − α)·B`: para superponer resultados sobre la imagen.

## 2.10 Convolución, bordes de la imagen, ruido y filtrado espacial

### La convolución a mano

`I'(x, y) = Σ Σ I(x+u, y+v)·H(u, v)` es la operación base de todas las operaciones de vecindad. Se implementa con ciclos sobre una matriz y un kernel de ejemplo y se compara con `cv2.filter2D`. Con el kernel [[1,2,1],[2,3,2],[1,2,1]]/15 sobre la esquina superior izquierda del ejemplo, la suma da 1239/15 ≈ 82,6.

### ¿Qué hacer en los bordes de la imagen?

Al centrar el kernel en un píxel del borde faltan vecinos. Hay cuatro soluciones: ceros (zero-padding), replicar el borde, envolver (wrap) y recortar (crop). En grietas importa: si una grieta toca el borde del recorte, el zero-padding crea un borde artificial que los detectores confunden con grieta. `BORDER_REFLECT` o `BORDER_REPLICATE` son mejores opciones.

### Ruido: simularlo y medirlo

Se definen funciones para ruido gaussiano y sal y pimienta, que sirven de dos formas:

1. Para ver qué filtro recupera mejor la grieta ante cada ruido.
2. Para medir la rugosidad natural de cada superficie: la diferencia entre la imagen y su mediana 3×3 aproxima el ruido de alta frecuencia. La rugosidad del concreto es ruido de alta frecuencia que compite con la grieta.

### Filtros de suavizado: media, gaussiano, mediana, máximo y mínimo

- **Media** (paso bajo): promedia la vecindad. Es sensible a valores extremos, crea grises nuevos y el suavizado crece con el tamaño de la máscara. Se incluye también la versión direccional.
- **Gaussiano:** pesos que decaen con la distancia, simetría rotacional, controlado por σ. Da mejores resultados que la media y no produce el efecto "rectangular". Se usa un suavizado gaussiano antes del gradiente para no amplificar la rugosidad.
- **Mediana:** elimina el ruido sal y pimienta y conserva los bordes.
- **Mínimo y máximo:** el filtro de mínimo extiende los píxeles oscuros, así que ensancha la grieta; el de máximo la borra. Son la erosión y la dilatación en gris (`cv2.erode`, `cv2.dilate`).

## 2.11 Transformaciones geométricas e interpolación

Las transformaciones geométricas conservan el valor de los píxeles pero cambian su posición: traslación, reflexión, rotación, escala e inclinación. En la exploración sirven para dos decisiones:

1. **Aumento de datos para la clase minoritaria:** una grieta rotada o reflejada sigue siendo una grieta. Con un desbalance de 5 a 1 o más, rotar y reflejar las imágenes C es una forma barata de balancear. Se compara con el submuestreo y la ponderación de clases.
2. **Elegir la interpolación al redimensionar:** vecino más cercano, bilineal o bicúbica cambian cómo se ve una grieta de 1 o 2 px.

## 2.12 Segmentación por umbralización

La umbralización convierte la imagen de grises en binaria con una función a trozos (`0 si I ≤ U`, `255 si I > U`). Supone un objeto sobre un fondo uniforme, y el umbral se busca en los mínimos locales del histograma. Se aplican cuatro variantes:

1. Umbral manual.
2. Multi-umbralización.
3. Umbral automático iterativo y su versión óptima, Otsu.
4. Umbralización adaptativa, para iluminación no uniforme como las sombras.

Como la grieta es más oscura que el fondo, se umbraliza con `THRESH_BINARY_INV` (o sobre el negativo) para que la grieta quede en blanco.

**Hallazgo importante:** Otsu y el método iterativo siempre parten la imagen en dos grupos, aunque no haya grieta. En la imagen sin grieta aparecen manchas blancas que serían falsas alarmas. El histograma de un parche de concreto suele ser unimodal (no hay un mínimo local entre grieta y fondo porque la grieta ocupa muy pocos píxeles), que es justo el caso en que el umbral simple no basta. La umbralización sola no clasifica; sirve como entrada para extraer características (área y forma de lo segmentado).

## 2.13 Detección de discontinuidades: puntos, líneas y bordes

La información de forma está en las discontinuidades: puntos, líneas y bordes, todos detectados con derivadas. Una grieta es literalmente una línea delgada y conectada, así que esta sección es probablemente la más importante de la exploración. La idea es usar la detección de bordes como señal, no como salida.

### Puntos (Laplaciano) y líneas (máscaras direccionales)

- **Laplaciano** `[[-1,-1,-1],[-1,8,-1],[-1,-1,-1]]`: responde a puntos aislados. Sus coeficientes suman 0, así que en zonas homogéneas da 0.
- **Máscaras de línea** horizontal, vertical, +45° y −45°: responden al máximo cuando hay una línea de 1 px en esa dirección. Se combinan con el máximo de las cuatro y un umbral T.

### Primera derivada y operadores de gradiente

La derivada discreta es `f'(x) ≈ f(x+1) − f(x)`, es decir el kernel `[-1, 1]`: vale 0 en zonas constantes y es distinta de 0 en rampas y escalones. Los operadores Sobel, Prewitt, Frei-Chen y Scharr la combinan con suavizado. La magnitud del gradiente se aproxima con `|Gx| + |Gy|` y la orientación con `arctan(Gy/Gx)`. La orientación interesa porque una grieta tiene una dirección dominante y la rugosidad no.

### Detector de Canny

Canny tiene tres pasos: (1) gradiente sobre la imagen suavizada con un gaussiano de σ, (2) supresión no máxima para dejar bordes de 1 px, y (3) histéresis con dos umbrales t1 < t2 para eliminar bordes falsos y cerrar contornos. Un σ grande detecta bordes de gran escala y un σ pequeño detecta rasgos finos. En grietas ese es justo el compromiso entre detectar grietas de 0,06 mm y no detectar la rugosidad.

Como los parches tienen poco contraste, la función `canny` expande el histograma por percentiles antes de suavizar (se puede probar `expandir=False` para ver la diferencia). Se mide la densidad de bordes (fracción de píxeles marcados) como número para el reporte.

### Densidad de bordes en toda la muestra

¿La densidad de bordes de Canny separa C de U en cada superficie? Es la primera característica candidata para la etapa de extracción de características.

## 2.14 Segmentación por regiones y operaciones lógicas

La segmentación por regiones construye las regiones directamente usando conectividad y funciona mejor que los bordes cuando hay ruido. Se prueban el crecimiento de regiones, la división con quadtree, las componentes conexas, la morfología y watershed, y se discuten los contornos activos.

### Crecimiento de regiones desde una semilla

Semillas: el 0,3 % de píxeles más oscuros de la imagen suavizada (probablemente sobre la grieta). Se agregan vecinos 8-conectados con `|intensidad_vecino − intensidad_semilla| < T`, usando una cola (`deque`).

El resultado depende de la elección de las semillas. Con T pequeño la región no sale de los puntos más oscuros; con T grande se desborda al concreto. Como la grieta tiene un degradado de intensidad a lo largo de su recorrido, un criterio de intensidad fijo le cuesta seguirla. Es otra razón para apoyarse en bordes y en corrección de fondo.

### División de regiones (quadtree)

Se parte de la imagen completa. Si un bloque no es homogéneo (aquí: tiene algún píxel más de T = 40 niveles por debajo de su mediana, es decir, contiene una estructura oscura) se divide en cuatro, y así sucesivamente. En una imagen con grieta los bloques pequeños se concentran sobre la grieta; en una sin grieta la partición queda gruesa. El número de hojas del quadtree es otra característica sencilla de heterogeneidad.

### Componentes conexas, morfología y operaciones lógicas

La máscara de Otsu corregida se limpia con una apertura morfológica y se cuentan regiones con `connectedComponentsWithStats`, filtrando por área mínima. Se miden las propiedades de la componente más grande: su longitud (lado mayor de la caja envolvente) y su relación de aspecto. Una grieta da una componente larga y delgada; una mancha da una componente compacta.

Las operaciones lógicas AND, OR, XOR y NOT permiten combinar máscaras. Por ejemplo, quedarse con los bordes de Canny que además son oscuros (AND) reduce los bordes de rugosidad clara.

### Watershed, GrabCut y contornos activos: ¿sirven aquí?

- **Watershed** separa objetos que se tocan usando la transformada de distancia. Sobre la máscara de grieta tiende a partirla en trozos, porque una grieta no son "objetos que se tocan". No aporta a la clasificación C/U.
- **GrabCut** necesita un rectángulo inicial alrededor del objeto, que un clasificador automático no tiene. Se descarta.
- **Contornos activos (snakes)** necesitan una curva inicial cerca del objeto y están pensados para objetos cerrados, mientras que una grieta es una curva abierta. Se descartan para esta etapa.

## 2.15 Primer vistazo al reconocimiento de patrones

Se sigue el razonamiento clásico de separar dos clases con una característica: medir una característica, graficar los histogramas por clase, trazar una línea de decisión y ver que mover el umbral cambia qué clase se equivoca. Luego se agrega una segunda característica y se grafica el espacio de dos características.

No es todavía el clasificador final, sino una prueba de separabilidad que dice qué características vale la pena llevar a la siguiente etapa.

### Línea de decisión y compromiso entre errores

Para la característica que mejor separe (se cambia en `F`), se barre el umbral y se mide, para cada valor, el porcentaje de imágenes con grieta detectadas y el de imágenes sin grieta bien descartadas. No existe un umbral que deje perfectas a las dos clases: hay que elegir qué error duele más. En inspección de infraestructura suele doler más no ver una grieta. Además se calcula la exactitud balanceada (promedio de ambos porcentajes), adecuada por el desbalance.

### Espacio de dos características

Se grafican dos características a la vez. Si las nubes de C y U se separan mejor en 2D que en cada histograma por separado, combinar características vale la pena, que es lo que harán el SVM y el Random Forest en las siguientes etapas.

## 2.16 Análisis estadístico de la variabilidad

Las secciones anteriores describen la variabilidad con medias, medianas y diagramas de caja, pero una diferencia vista en una gráfica no es todavía un hallazgo: con 300 imágenes por grupo puede deberse al azar del muestreo. Esta sección convierte las observaciones en afirmaciones con respaldo estadístico para cada variable medida (brillo medio, contraste, densidad de Canny, longitud y aspecto de la componente mayor, hojas del quadtree y saturación).

| Pregunta | Herramienta |
|---|---|
| ¿La proporción de grietas depende de la superficie? | χ² de independencia, V de Cramér, IC de Wilson |
| ¿Qué tan precisas son las medias y dispersiones? | IC al 95 % por bootstrap |
| ¿Se cumplen normalidad y homocedasticidad? | Shapiro-Wilk, D'Agostino, Levene, Brown-Forsythe, Q-Q de residuos |
| ¿Cuánto de la variabilidad explican la superficie, la clase y su interacción? | ANOVA factorial 3 × 2 (tipo II) con η² y ω² parciales; versiones robusta (HC3) y por rangos |
| ¿En qué superficie separa cada variable a C de U, y cuánto? | Welch, Mann-Whitney, δ de Cliff con IC, Tukey HSD, corrección de Holm |
| ¿Las grietas cambian también la dispersión? | Brown-Forsythe C vs U |
| ¿Cuánta variabilidad viene de la foto original? | Modelo lineal mixto, coeficiente de correlación intraclase (ICC) |
| ¿Alcanza el tamaño de muestra (300 por grupo)? | Análisis de potencia |

**Diseño.** Los datos forman un diseño factorial superficie (3 niveles) × clase (2 niveles) con 300 recortes por celda. Además hay un tercer factor, aleatorio y anidado en la superficie: la foto original (`id_foto`). No se controló al muestrear, y la sección de componentes de varianza mide su peso.

**Convenciones.** α = 0,05. Cuando se hacen muchas pruebas a la vez se ajustan los p-valores con Holm, que controla la probabilidad de tener al menos un falso positivo. Junto a cada p-valor se reporta un tamaño de efecto, porque con n grande hasta diferencias irrelevantes salen "significativas". Las funciones quedan en `lib_grietas/estadistica.py` para reutilizarlas en los notebooks 002 a 005.

### ¿La prevalencia de grietas depende de la superficie?

Se prueba con el χ² de independencia sobre el inventario completo (56 092 recortes) y se mide la fuerza de la asociación con la V de Cramér. Cada proporción lleva su IC de Wilson, preferible al IC de Wald cuando la proporción está lejos de 0,5.

El χ² trata cada recorte como independiente, y no lo son (salen de 230 fotos). Por eso también se calcula un IC por conglomerados, remuestreando fotos completas y no recortes. Si el IC por fotos es mucho más ancho, la información efectiva es menor de lo que sugieren los 56 mil recortes.

**Lectura.** La prevalencia de grietas no es la misma en las tres superficies, y la V de Cramér dice cuánto pesa esa asociación (0,1 es débil, 0,3 moderada). Para el modelado esto implica que la partición debe estratificar por superficie y clase, y que la exactitud global estaría dominada por el pavimento (la superficie más grande y más desbalanceada), así que las métricas se reportan también por superficie.

El hallazgo metodológico más importante es que el IC por fotos es varias veces más ancho que el IC que trata los recortes como independientes. El tamaño de muestra efectivo está más cerca del número de fotos (230) que del número de recortes (56 092).

### Estadísticos descriptivos con intervalos de confianza

Se reúnen en `var_df` las variables medidas sobre la misma muestra estratificada. Para cada celda superficie × clase se reporta media, mediana y desviación estándar con IC al 95 % por bootstrap (2 000 remuestreos), y el coeficiente de variación (CV = desviación/media), que permite comparar la dispersión de variables con unidades distintas.

### Supuestos del ANOVA

El ANOVA clásico supone independencia de las observaciones, normalidad de los residuos dentro de cada grupo y homocedasticidad (misma varianza en todos los grupos).

- **Independencia:** se viola en parte porque varios recortes salen de la misma foto. Se cuantifica más adelante con el ICC.
- **Normalidad:** Shapiro-Wilk y D'Agostino-Pearson por grupo, más gráficas Q-Q de los residuos. Con n = 300 estas pruebas detectan desviaciones pequeñas, así que la gráfica Q-Q pesa más que el p-valor. Por el teorema del límite central, el ANOVA tolera desviaciones moderadas de normalidad con grupos de este tamaño y balanceados.
- **Homocedasticidad:** Levene (centrado en la media) y Brown-Forsythe (centrado en la mediana, robusto a colas pesadas). El ANOVA es sensible a varianzas desiguales, sobre todo si la razón entre la mayor y la menor supera 3 o 4.

Si los supuestos fallan, se contrasta el ANOVA clásico con dos alternativas: errores robustos HC3 (corrige la heterocedasticidad) y ANOVA sobre rangos (no asume normalidad). Si las tres coinciden, la conclusión es robusta.

### ANOVA factorial superficie × clase

Para cada variable *y* se ajusta el modelo

$$y_{ijk} = \mu + \alpha_i\,(\text{superficie}) + \beta_j\,(\text{clase}) + (\alpha\beta)_{ij} + \varepsilon_{ijk}$$

y se descompone la varianza total en la parte que explica la superficie, la que explica la clase, la de la interacción y la residual. Se usa suma de cuadrados tipo II, adecuada para un diseño balanceado.

- **η² parcial** = SC_efecto / (SC_efecto + SC_residual): fracción de la variabilidad atribuible a ese efecto (0,01 pequeño, 0,06 mediano, 0,14 o más grande).
- **ω² parcial:** versión menos sesgada de η², conveniente con muestras finitas.
- Una interacción significativa significa que la diferencia C − U cambia según la superficie. Para el clasificador implica que un umbral único no sirve para las tres superficies y anticipa problemas de generalización cruzada (entrenar en una superficie y probar en otra).

Una buena característica para detectar grietas tiene un η² de la clase alto. Si la superficie pesa mucho más que la clase, la característica mide sobre todo el tipo de concreto y no la grieta.

### Comparaciones C vs U dentro de cada superficie

El ANOVA dice si hay efecto; ahora se localiza dónde. Para cada superficie y variable:

- **t de Welch** (compara medias sin asumir varianzas iguales) y **U de Mann-Whitney** (compara distribuciones sin asumir normalidad).
- **δ de Cliff** con IC bootstrap: P(C > U) − P(C < U). Va de −1 a 1 y se relaciona con el área bajo la curva ROC de la variable sola: AUC = (δ + 1)/2. Es una medida directa de poder discriminante.
- **g de Hedges:** diferencia de medias en unidades de desviación estándar.
- Con 7 variables × 3 superficies = 21 comparaciones, los p-valores se ajustan con Holm.

Después, Tukey HSD compara los seis grupos superficie × clase de una variable, todos contra todos, con control del error de familia.

### ¿La grieta cambia también la dispersión?

Una grieta puede desplazar el nivel de una característica y también volverla más variable (hay grietas finas y anchas, rectas y ramificadas). Una buena característica tiene poca variación dentro de la clase. Se comparan las varianzas de C y U con Brown-Forsythe y se mide la razón de desviaciones estándar con IC bootstrap.

### Componentes de varianza: el peso de la foto original

Los recortes de una misma foto comparten iluminación, cámara y textura. Se cuantifica con un modelo lineal mixto:

$$y = \text{superficie} \times \text{clase} \;+\; u_{\text{foto}} + \varepsilon,\qquad u_{\text{foto}} \sim N(0, \sigma^2_{\text{foto}}),\; \varepsilon \sim N(0, \sigma^2_{\varepsilon})$$

El coeficiente de correlación intraclase, ICC = σ²_foto / (σ²_foto + σ²_ε), es la fracción de la variabilidad residual que se explica solo por venir de la misma foto. Si el ICC es alto (más de 0,1 o 0,2), dos recortes de la misma foto se parecen mucho más que dos recortes al azar, y entonces:

1. Una partición aleatoria por recorte pone casi duplicados en entrenamiento y prueba, y las métricas salen infladas (fuga de información). Hay que partir por foto.
2. Los IC y las pruebas que tratan los recortes como independientes son optimistas. El factor de diseño, DEFF = 1 + (m − 1)·ICC, con m recortes por foto, dice cuántas veces se infla la varianza, y n/DEFF es el tamaño de muestra efectivo.

### Potencia: ¿alcanzan 300 imágenes por grupo?

La potencia es la probabilidad de detectar un efecto que sí existe. Se calcula (prueba t de dos muestras, α ajustado por Bonferroni para 21 comparaciones, potencia 0,8):

1. El efecto mínimo detectable (en unidades de g de Hedges) con 300 frente a 300 imágenes, y con el n efectivo.
2. El n por grupo necesario para detectar el efecto observado de cada variable en cada superficie. Si es mayor que 300, un resultado "no significativo" no prueba que no haya diferencia: puede faltar muestra.

### Síntesis del análisis de variabilidad

1. **Prevalencia.** La proporción de grietas depende de la superficie (χ² ≈ [896], p < 0,001), aunque la asociación es débil (V de Cramér ≈ [0,13]): muros [21 %], tableros [15 %], pavimento [11 %]. El IC por fotos es [2,4 a 5,4] veces más ancho que el IC por recortes: la información efectiva está más cerca de 230 fotos que de 56 mil recortes.
2. **Supuestos.** La normalidad se rechaza en casi todos los grupos y las varianzas no son homogéneas. Por eso cada ANOVA se repitió con errores HC3 y sobre rangos: las conclusiones coinciden en [18 de 21] efectos, y las discrepancias son interacciones pequeñas.
3. **Qué explica la variabilidad.** La superficie domina la variabilidad del brillo, del contraste, de las hojas del quadtree y de la saturación (η² ≈ [0,22–0,44]). La clase explica una parte mucho menor: la mayor es la longitud de la componente mayor (η² ≈ [0,17], efecto grande), seguida de la densidad de Canny ([0,08]). La mayoría de las medidas globales describen qué concreto es, no si tiene grieta.
4. **Interacciones.** Hay interacción superficie × clase en la densidad de Canny (η² ≈ [0,05]) y en otras variables: la diferencia C − U cambia de signo o de tamaño según la superficie. Anticipa que un modelo entrenado en una superficie transferirá mal a otra.
5. **Tamaños de efecto.** Solo la longitud de la componente mayor tiene un δ de Cliff de mediano a grande en las tres superficies (AUC univariada ≈ [0,70–0,80]). La saturación no difiere entre C y U en muros ni en pavimento, lo que confirma la decisión de trabajar en gris.
6. **Dispersión.** Las grietas aumentan la variabilidad de la longitud y del aspecto de la componente mayor (desviación de C [2,5 a 3,6] veces la de U, p < 0,001). La clase C es heterogénea (grietas finas y anchas), lo que pide un clasificador flexible y no un umbral único.
7. **Peso de la foto original.** El ICC va de [0,09] (aspecto) a [0,81] (saturación): entre 10 % y 80 % de la variabilidad residual se explica solo por la foto. Con [7,9] recortes por foto en la muestra, el factor de diseño llega a [6,5]. La partición por foto no es opcional, y los IC de las etapas siguientes se calculan remuestreando fotos.
8. **Potencia.** Con 300 imágenes por grupo se detectan efectos desde g ≈ [0,32], pero con el n efectivo (unas [87] por grupo) el mínimo detectable sube a g ≈ [0,60]. Los efectos "no significativos" pueden deberse a falta de muestra efectiva y no a ausencia de efecto.

## 2.17 Conclusiones de la exploración y decisiones para las siguientes etapas

**Descripción del dataset**

1. 56 092 imágenes RGB de 256 × 256 px, 8 bits por canal, sin archivos corruptos en la muestra. Cada JPG pesa unos 8 a 15 KB frente a 192 KB sin comprimir.
2. Desbalance fuerte y distinto por superficie: tableros 5,7 : 1, pavimento 8,3 : 1, muros 3,7 : 1. Obliga a usar métricas como la exactitud balanceada y el F1 de la clase C, y a tratar el desbalance (submuestreo, ponderación, umbral movido y aumento geométrico).
3. **Fuga de información:** todas las fotos originales aportan recortes a C y a U ([54/54] tableros, [72/72] muros, [99/104] pavimentos). La partición debe hacerse por foto original (`id_foto`), no por recorte.

**Imagen y color**

4. Tableros y muros son casi grises (saturación media de [4 a 16]). El pavimento tiene algo más de color ([28]), pero igual en C y U. Se trabaja en escala de grises.
5. Bajo contraste: el rango p5–p95 ocupa unos [30 niveles] en tableros y muros. Justifica la expansión por percentiles o CLAHE antes de detectar bordes.
6. El brillo medio de C y U es casi igual, así que las estadísticas globales no bastan. La desviación estándar es algo mayor en C.

**Procesamiento y segmentación**

7. La corrección de fondo por resta (fondo − imagen) aísla la grieta de sombras e iluminación. Se usan bordes REFLECT en los filtros.
8. El suavizado gaussiano antes del gradiente reduce la rugosidad; σ controla el compromiso entre grieta fina y ruido.
9. La umbralización global (Otsu o iterativa) siempre produce una región aunque no haya grieta. No sirve como clasificador, pero sí como paso para medir forma.
10. Las máscaras de línea, el gradiente y Canny resaltan la grieta como estructura delgada, conectada y orientada.
11. Watershed, GrabCut y snakes no se ajustan al problema y se descartan.

**Hacia la siguiente etapa**

12. Características candidatas: densidad de bordes, longitud y aspecto de la componente mayor, desviación estándar y hojas del quadtree. Se ordenan con la tabla `ranking` de la sección de reconocimiento de patrones (con ninguna sola se espera una separación alta). A ellas se suman textura (GLCM) y orientación dominante.
13. Ninguna característica sola separa perfectamente, así que se justifica combinar varias en un clasificador.

**Resumen de técnicas y para qué sirvieron**

| Técnica | Uso en la exploración |
|---|---|
| Origen y adquisición del dataset | Contexto del dataset |
| Imagen digital, f(x,y), b = N·M·m·C | Verificar formato, integridad y memoria |
| Problemas de la visión artificial | Catálogo de dificultades visuales |
| Muestreo y cuantización | Cuánto se puede reducir sin perder la grieta |
| RGB, HSV, Lab | Decidir trabajar en gris |
| Histograma | Estadísticas por clase y superficie |
| Expansión, ecualización y CLAHE | Recuperar el contraste de grietas finas |
| Transformaciones lineales, negativo, gamma | Realce; saturación y overflow |
| Promedio, resta de fondo, división, mezcla | Imagen media; corregir sombras |
| Convolución y bordes de la imagen | Base de los filtros; elegir REFLECT |
| Ruido gaussiano y sal y pimienta | Medir rugosidad y comparar filtros |
| Media, gaussiano, mediana, mínimo y máximo | Suavizado previo al gradiente |
| Traslación, rotación, reflexión, escala, interpolación | Aumento de datos; redimensionar |
| Umbral manual, multi-umbral, iterativo, Otsu, adaptativo | Segmentar zonas oscuras y ver sus límites |
| Laplaciano y máscaras de línea | Realzar estructuras lineales |
| Derivada, Sobel, Prewitt, Frei-Chen, Scharr, orientación | Gradiente y dirección de la grieta |
| Canny (σ, histéresis) y densidad de bordes | Característica candidata |
| Crecimiento de regiones, quadtree | Segmentar la grieta; medir heterogeneidad |
| Componentes conexas, morfología, AND/OR/XOR/NOT | Longitud y aspecto de la grieta |
| Watershed, GrabCut, snakes | Evaluados y descartados |
| Histogramas por clase, línea de decisión, dos características | Prueba de separabilidad |

**Pendiente:** buscar la manera de no confundir grietas con uniones de bloques naturales del concreto, por ejemplo en la imagen W7069. Se resuelve en el notebook 002.

---

# 3. 002 · Preprocesamiento y partición de los datos

El notebook 001 terminó con decisiones concretas: trabajar en gris, recuperar el contraste (expansión, ecualización o CLAHE), suavizar antes del gradiente, corregir el fondo, partir por foto original y desconfiar de la umbralización global. También dejó una pregunta abierta: cómo no confundir grietas con juntas del concreto (W7069). Este notebook convierte esas ideas en una cadena de preprocesamiento elegida con un experimento, no a ojo, y fija la partición de los datos que usan todos los notebooks siguientes.

**Mapa del notebook**

| # | Sección | Etapa |
|---|---|---|
| 0 | Configuración | |
| 1 | Inventario y verificación | Adquisición |
| 2 | Partición por foto original: prueba retenida, 5 pliegues de validación, verificación estadística | Metodología |
| 3 | Conjunto de afinación (solo entrenamiento) | Metodología |
| 4 | Las etapas una por una: normalización, suavizado, realce lineal | Procesamiento |
| 5 | Experimento factorial para elegir la cadena: AUC por pliegue, ANOVA, Friedman–Nemenyi | Procesamiento |
| 6 | Umbral de la máscara elegido por experimento, con su tasa de falsa alarma | Segmentación |
| 7 | ¿El preprocesamiento reduce la variabilidad de adquisición? ICC, Brown-Forsythe, η² | Procesamiento |
| 8 | Grietas vs. juntas (foto W7069) | Segmentación |
| 9 | Resolución de entrada para la CNN | Procesamiento |
| 10 | Artefactos guardados y conclusiones | |

**Regla principal:** ningún parámetro se elige mirando el conjunto de prueba. La partición se hace primero y todo lo demás usa solo entrenamiento.

## 3.0 Configuración

Se usan `scipy` y `statsmodels` (pruebas estadísticas), `scikit-learn` (partición agrupada y AUC) y `joblib` (procesar imágenes en paralelo). Instalación: `pip install -r ../requirements.txt`.

## 3.1 Inventario y verificación

Se reconstruye el inventario del notebook 001 con rutas relativas a la carpeta del dataset (`archivo`), para que los CSV sirvan en cualquier computador.

## 3.2 Partición por foto original

### Por qué y cómo

El notebook 001 mostró que todas las fotos aportan recortes de ambas clases y que una parte importante de la variabilidad de cada característica se explica solo por la foto de origen (ICC). Si se parte por recorte, el modelo ve en prueba recortes "hermanos" de los de entrenamiento y la métrica mide memoria de la foto, no detección de grietas.

Se usa `StratifiedGroupKFold` de scikit-learn:

- **grupos** = `id_foto`: una foto entera cae en un solo lado de la partición;
- **estratos** = superficie × clase: cada lado conserva, en lo posible, la proporción de cada combinación.

Se hacen dos niveles:

1. **Prueba retenida** (cerca del 20 % de las fotos). Se usa una sola vez, en el notebook 005.
2. **5 pliegues de validación cruzada** dentro del 80 % restante (`fold_cv`), también agrupados por foto. Sirven para afinar el preprocesamiento (aquí), seleccionar características (003) y comparar modelos (004).

Se guarda además una partición aleatoria por recorte (`particion_aleatoria`), que no se usa para decidir nada: el notebook 004 la usa para medir cuánto infla las métricas la fuga de información.

### Verificación de la partición

1. Sin fotos compartidas entre entrenamiento y prueba, ni entre pliegues.
2. Homogeneidad de la composición: χ² de homogeneidad de la distribución superficie × clase entre entrenamiento y prueba (H₀: misma composición). Lo deseado es un p-valor alto, es decir, que no haya evidencia de que los dos lados difieran.
3. Tamaño de cada pliegue en recortes y en fotos.

**Lectura.** Con grupos (fotos) de unos 250 recortes no es posible igualar las proporciones exactamente, porque cada foto entra entera. Lo que importa es que la V de Cramér sea pequeña (< 0,1): las diferencias de composición que quedan son despreciables aunque el χ² las detecte por el gran número de recortes.

## 3.3 Conjunto de afinación

Para comparar decenas de configuraciones no hace falta procesar 45 mil imágenes. Se toman, solo de entrenamiento, hasta `N_AFIN` recortes por pliegue × superficie × clase. Mantener el pliegue como bloque permite repetir la medición en 5 grupos de fotos independientes y hacer inferencia (la variabilidad entre pliegues es la variabilidad entre fotos, que es la relevante).

## 3.4 Las etapas del preprocesamiento

Las funciones quedan en `lib_grietas/preprocesamiento.py` para que los notebooks 003 a 005 apliquen exactamente la misma cadena.

| Etapa | Opciones evaluadas | Por qué |
|---|---|---|
| Normalización de contraste | ninguna, expansión p1–p99, ecualización global, CLAHE | rango útil p5–p95 de unos 30 niveles en tableros y muros; la ecualización global amplifica la rugosidad |
| Suavizado | ninguno, gaussiano σ = 1, gaussiano σ = 2, mediana 3×3 | la rugosidad es ruido de alta frecuencia; σ controla grieta fina vs. ruido |
| Realce de la grieta | corrección de fondo (mediana 31), black-hat con disco, black-hat + apertura lineal en 8 orientaciones | la grieta es oscura, delgada, conectada y orientada |

**El realce lineal, paso a paso**

1. **Black-hat** con un disco de 15 px: `cierre(I) − I`. El cierre rellena los valles oscuros más angostos que el disco, así que la resta deja solo las estructuras oscuras delgadas (grieta, poros, granos oscuros) y elimina la iluminación de fondo.
2. **Apertura con un segmento** de L = 15 px en la orientación θ: sobrevive solo lo que contiene un segmento de 15 px en esa dirección. Una grieta orientada a θ sobrevive; un poro o un grano (más cortos que 15 px en cualquier dirección) desaparece.
3. **Máximo sobre 8 orientaciones** (0°, 22,5°, …, 157,5°): la grieta sobrevive en la orientación que le corresponde, sea cual sea.

El resultado es un mapa donde la grieta queda brillante y la rugosidad isotrópica se apaga.

## 3.5 Experimento factorial para elegir la cadena

### Diseño

Mirar dos imágenes no basta para elegir. Se plantea un experimento factorial completo:

- **Factores:** normalización (5 niveles: ninguna, percentiles, ecualización, CLAHE clip 2, CLAHE clip 4) × suavizado (4) × realce (3) = 60 configuraciones.
- **Respuesta:** para cada imagen se resume el mapa de realce en un número, el percentil 99,5 de la respuesta (la grieta ocupa menos del 2 % del recorte, así que el p99,5 mira la estructura más fuerte). Con ese número como puntaje se calcula el AUC-ROC entre C y U: la probabilidad de que un recorte con grieta tenga mayor puntaje que uno sin grieta. AUC = 0,5 es azar y AUC = 1 es separación perfecta. No depende de ningún umbral ni del desbalance.
- **Bloques:** el AUC se calcula por separado en cada pliegue × superficie (5 × 3 = 15 bloques de fotos distintas). Así cada configuración tiene 15 réplicas independientes y se pueden aplicar pruebas estadísticas.

Es la versión cuantitativa de la prueba de separabilidad del notebook 001, aplicada a la cadena completa y no a una sola característica.

### ANOVA del experimento: ¿qué etapa importa más?

Se ajusta un modelo lineal al AUC con los tres factores del preprocesamiento, sus interacciones dobles, la superficie (y su interacción con el realce) y el pliegue como bloque:

`AUC ~ normalización + suavizado + realce + normalización:realce + suavizado:realce + normalización:suavizado + superficie + superficie:realce + pliegue`

El η² parcial de cada término dice qué fracción de la variabilidad del AUC explica. Así se responde con números si vale la pena el CLAHE o si importa más el suavizado o el realce. Una interacción superficie:realce significativa indicaría que la mejor forma de realzar depende de la superficie.

### Comparación de las mejores configuraciones: Friedman y Nemenyi

El ANOVA dice qué factores importan; falta elegir una configuración. Se toman las 10 de mayor AUC medio y la del notebook 001 (`ninguna|gauss2|fondo`) como referencia. La prueba de Friedman compara configuraciones con los 15 bloques como réplicas, sin asumir normalidad: ordena las configuraciones dentro de cada bloque y prueba si los rangos medios difieren. Si difieren, la diferencia crítica de Nemenyi (CD) dice qué pares son distinguibles: dos configuraciones cuyos rangos medios difieren menos que la CD son estadísticamente equivalentes. Entre equivalentes se prefiere la más simple.

Además, la prueba de rangos con signo de Wilcoxon (pareada por bloque, Holm) compara la mejor configuración contra cada una de las demás.

### Elección: no inferioridad y parsimonia

Que Nemenyi no distinga dos configuraciones no significa que sean iguales: con 15 bloques la prueba tiene poca potencia. Para decidir se usa una prueba de no inferioridad con margen δ = 0,01 de AUC: una configuración es aceptable si el límite superior del IC al 90 % de la diferencia pareada *AUC(mejor) − AUC(configuración)* es menor que 0,01. Es decir, hay evidencia de que no es peor que la mejor en más de un punto de AUC. Entre las aceptables se elige la más simple, con este orden de costo: normalización `ninguna < percentiles < ecualizacion < clahe2 = clahe4`; suavizado `ninguno < gauss1 = mediana3 < gauss2`; realce `fondo < blackhat < blackhat_lineal`.

Después se estudia la sensibilidad a la longitud L del segmento (11, 15, 21, 31 px) con la configuración elegida: un L corto confunde poros alargados con grietas y uno largo borra grietas cortas o curvas.

## 3.6 Umbral de la máscara

El notebook 001 mostró que Otsu siempre parte la imagen en dos, aunque no haya grieta. Aquí el umbral T sobre la respuesta del realce se fija una sola vez para todas las imágenes (la normalización elegida hace comparables las respuestas), con el mismo diseño experimental: para cada T de una rejilla (definida por la tasa de falsa alarma por píxel deseada en U: 10 %, 5 %, …, 0,05 %) se calcula en cada imagen la longitud de la componente mayor de la máscara (la característica más discriminante del notebook 001) y su AUC por bloque. Se elige el T de mayor AUC medio y se contrasta con la prueba de Friedman.

Para cada T se reporta también la tasa de falsa alarma por píxel en las imágenes sin grieta (fracción de píxeles de U por encima de T), que traduce el umbral al compromiso entre errores.

## 3.7 ¿El preprocesamiento reduce la variabilidad de adquisición?

Un buen preprocesamiento debe quitar la variabilidad que no tiene que ver con la grieta: iluminación, exposición, tipo de concreto. Se mide sobre el conjunto de afinación, antes y después de la normalización y el suavizado elegidos:

1. **ICC por foto** del brillo medio y del rango p5–p95: ¿cuánto pesa la foto de origen?
2. **η² parcial de la superficie** (ANOVA superficie × clase): ¿cuánto depende el brillo o el contraste del tipo de superficie?
3. **Brown-Forsythe** entre fotos: ¿las fotos tienen dispersiones de brillo más parecidas tras normalizar?

Si el ICC y el η² de la superficie bajan, el clasificador tiene menos variabilidad irrelevante que aprender y debería generalizar mejor entre superficies.

## 3.8 Grietas vs. juntas: la foto W7069

En la foto de muro W7069 hay una junta de construcción horizontal (marca del encofrado) que atraviesa todo el muro. Es una línea oscura, delgada y conectada, igual que una grieta, pero la mayoría de sus recortes están etiquetados U.

Se reconstruye la foto a partir de sus 252 recortes (cuadrícula de 18 × 14, índices en orden de lectura) y se compara la respuesta del realce con la etiqueta. Luego se miden dos propiedades geométricas que distinguen una junta de una grieta:

- **Rectitud:** razón entre el autovalor menor y el mayor de la matriz de covarianza de los píxeles de la componente (PCA de sus coordenadas). Una junta es casi una recta perfecta (razón cercana a 0); una grieta serpentea.
- **Alineación con los ejes de la imagen:** las juntas de encofrado y de pavimento son horizontales o verticales; las grietas no tienen orientación preferida.

Estas dos medidas se agregan a las características del notebook 003.

**Lectura.** En W7069 los recortes de la junta tienen componentes más rectas y alineadas con el eje horizontal que las grietas. En todo el conjunto, el δ de Cliff de la alineación con ejes indica si esa propiedad se generaliza: un δ negativo significa que las componentes de los recortes C están menos alineadas con los ejes que las de los U, que es lo esperado si muchas estructuras lineales de los U son juntas y bordes. Por eso el notebook 003 incluye rectitud, alineación y tortuosidad del esqueleto, y el 005 revisa los falsos positivos buscando juntas.

## 3.9 Resolución de entrada para la CNN

Se mide si la grieta sobrevive al reducir la imagen: se reduce la imagen normalizada a 128, 96 y 64 px (interpolación por área, que promedia y evita aliasing), se realza con un segmento proporcional al tamaño y se calcula el AUC por bloque. La resolución elegida para la CNN es la más pequeña cuyo AUC no es significativamente menor que el de 256 px (Wilcoxon pareado por bloque, Holm). Reducir acelera el entrenamiento en CPU sin perder la señal.

## 3.10 Artefactos guardados

| Archivo | Contenido | Lo usa |
|---|---|---|
| `salidas/particion.csv` | un recorte por fila: archivo relativo, superficie, clase, id_foto, `particion`, `fold_cv`, `particion_aleatoria` | 003, 004, 005 |
| `salidas/parametros_preprocesamiento.json` | configuración elegida, L, umbral T, tamaño de la CNN | 003, 004 |
| `salidas/preprocesamiento/*.csv` | AUC del experimento, ANOVA, Friedman, variabilidad antes/después | informe |
| `lib_grietas/preprocesamiento.py` | funciones de la cadena | 003, 004, 005 |

## 3.11 Conclusiones del preprocesamiento

1. **Partición.** 80 % / 20 % de las fotos ([183] / [47]), sin fotos compartidas y con composición superficie × clase equivalente (χ² p ≈ [0,30], V de Cramér ≈ [0,01]). Cinco pliegues agrupados por foto para la validación cruzada.
2. **La etapa que más pesa es la normalización** (η² parcial ≈ [0,33]), seguida del realce ([0,24]). El suavizado casi no importa (p ≈ [0,17]). Las interacciones normalización × realce y superficie × realce son significativas: no hay una receta universal y la decisión debe medirse.
3. **CLAHE y la ecualización global empeoran la separabilidad** frente a la expansión p1–p99 (ΔAUC ≈ [−0,05]), porque amplifican la rugosidad tanto como la grieta. Es un resultado contrario a la intuición inicial, respaldado por Friedman y Wilcoxon, que vale la pena discutir en el informe.
4. **El realce lineal (black-hat + apertura con segmento en 8 orientaciones) es el mejor de los tres** en todas las normalizaciones. La cadena elegida por no inferioridad y parsimonia es **expansión p1–p99 → mediana 3×3 → black-hat lineal**, con L = [21] px (Friedman p ≈ [0,005]).
5. **Umbral de la máscara:** T = [95] niveles, equivalente a una falsa alarma del [0,5 %] de los píxeles en imágenes sanas. Maximiza el AUC de la longitud de la componente mayor ([0,73]).
6. **Juntas (W7069).** Los recortes de la junta horizontal tienen componentes casi perfectamente alineadas con el eje (alineación ≈ [0,94] frente a [0,17] en grietas). En todo el conjunto, la rectitud separa C de U, pero la alineación con ejes solo ayuda en pavimento. Ambas pasan al notebook 003 y los falsos positivos se revisan en el 005.
7. **Resolución.** Reducir a 128 o 96 px no pierde separabilidad de forma significativa (Wilcoxon-Holm p ≈ [0,66]); a 64 px sí (ΔAUC ≈ [−0,03], p ≈ [0,03]). La CNN usa [96] px.
8. **Variabilidad de adquisición.** Comparar en la tabla de la sección 3.7 el ICC y el η² de superficie antes y después de la normalización, y escribir si la cadena reduce la dependencia de la foto y de la superficie.

---

# 4. 003 · Extracción, análisis estadístico y selección de características

El notebook 002 dejó cada recorte convertido en una imagen normalizada, un mapa de realce de la grieta y una máscara binaria. Aquí se describe cada recorte con un vector de números, se analiza estadísticamente qué tan discriminante y qué tan variable es cada característica, y se seleccionan las que pasan al clasificador.

**Mapa del notebook**

| # | Sección |
|---|---|
| 0 | Configuración y datos de entrada |
| 1 | Las familias de características y por qué |
| 2 | Extracción sobre las 56 092 imágenes |
| 3 | Control de calidad de la matriz de características |
| 4 | Análisis de variabilidad de cada característica (solo entrenamiento): δ de Cliff y AUC con IC, ANOVA superficie × clase, ICC por foto, redundancia |
| 5 | Selección: filtro, selección hacia adelante con validación agrupada, estabilidad, PCA |
| 6 | Representaciones que pasan al notebook 004 |
| 7 | Conclusiones |

**Regla:** todo el análisis y la selección se hacen con los datos de entrenamiento. Si la prueba influyera en qué características se eligen, su métrica final estaría sesgada a favor (fuga por selección).

## 4.1 Familias de características

Las características deben ser discriminantes (valores distintos entre clases), robustas (parecidas dentro de una clase), independientes (no redundantes) y pocas. Se extraen cinco familias interpretables y una sexta, HOG, como representación de contraste:

| Prefijo | Familia | Qué mide en una grieta |
|---|---|---|
| `po_` | Primer orden: media, desviación, asimetría, curtosis, entropía, uniformidad, percentiles | La grieta añade una cola oscura al histograma: asimetría negativa, p5 más bajo |
| `glcm_` | Co-ocurrencia (Haralick): contraste, disimilitud, homogeneidad, energía, correlación, a 1, 3 y 5 px; media y rango entre 4 ángulos | El concreto rugoso es isotrópico; la grieta vuelve la textura dependiente de la dirección (rango alto) |
| `bor_` | Gradiente Sobel y Prewitt, densidad de Canny, coherencia del tensor de estructura, dispersión de la orientación | Una grieta concentra el gradiente en una dirección; la rugosidad lo dispersa |
| `lin_` | Respuesta del realce lineal: percentiles, fracción sobre T, anisotropía entre orientaciones | Intensidad de la estructura lineal oscura |
| `forma_` | Sobre la máscara y su componente mayor: área, perímetro, ejes, excentricidad, solidez, extensión, Feret, circularidad, aspecto de la caja, longitud y tortuosidad del esqueleto, rectitud, alineación con los ejes, bordes tocados, momentos de Hu, número de Euler | Grieta = componente larga, delgada, poco sólida y sinuosa; junta = larga pero recta y horizontal o vertical |
| HOG | Histograma de gradientes orientados (324 valores) | Representación densa no diseñada a mano, para comparar |

El código está en `lib_grietas/caracteristicas.py`.

## 4.2 Extracción sobre todo el dataset

Se procesan las 56 092 imágenes en paralelo y por lotes, sin cargarlas todas en memoria. El resultado se guarda en `salidas/caracteristicas.csv.gz` y `salidas/hog.npy`. Si ya existen, se cargan (`RECALCULAR = True` fuerza la extracción). En un portátil de 8 núcleos tarda de 5 a 10 minutos.

## 4.3 Control de calidad

Se revisan valores faltantes o infinitos, características constantes o casi constantes (no aportan) y rangos. Una característica con más del 95 % de valores iguales (por ejemplo, ceros cuando la máscara está vacía) se marca para revisión.

## 4.4 Análisis estadístico de la variabilidad de cada característica

Solo con entrenamiento. Cuatro preguntas, cada una con su herramienta (las mismas del notebook 001, ahora sobre unos 45 mil recortes y unas 70 características):

1. **¿Discrimina?** δ de Cliff y AUC univariada por superficie, con IC bootstrap y p-valores de Mann-Whitney ajustados por Benjamini-Hochberg (con unas 200 pruebas se controla la tasa de falsos descubrimientos, más adecuada que Holm para un tamizaje).
2. **¿Qué explica su variabilidad?** ANOVA superficie × clase sobre rangos: η² parcial de la clase, de la superficie y de la interacción. Una buena característica tiene η² de clase alto y η² de superficie e interacción bajos, porque así generaliza entre superficies.
3. **¿Depende de la foto?** ICC por foto (modelo mixto). Un ICC alto indica que la característica mide sobre todo condiciones de adquisición.
4. **¿Es redundante?** Correlación de Spearman y agrupamiento jerárquico.

Con n ≈ 45 000 casi cualquier diferencia es "significativa", así que las decisiones se basan en los tamaños de efecto y sus IC, no en el p-valor.

**Cómo leer el gráfico.** Arriba a la izquierda están las características ideales: separan C de U (η² de clase alto) sin depender de la superficie. Abajo a la derecha están las que describen sobre todo el tipo de concreto (por ejemplo, estadísticos de brillo): útiles para saber dónde se está, pero peligrosas para generalizar a superficies nuevas. Las líneas punteadas marcan η² = 0,06 (efecto mediano) y η² = 0,14 (grande).

## 4.5 Selección de características

Con más características de las necesarias, el clasificador se ajusta al ruido (maldición de la dimensionalidad). Se aplican y comparan cuatro métodos:

1. **Filtro:** ordenar por |δ de Cliff| e información mutua, quitando redundantes (una por grupo con |ρ| ≥ 0,9).
2. **Selección hacia adelante** (tipo wrapper): se parte del conjunto vacío y en cada paso se agrega la característica que más sube la exactitud balanceada de una regresión logística (con pesos de clase), medida con los 5 pliegues agrupados por foto del notebook 002. Así la selección optimiza lo que importa (generalizar a fotos nuevas) y el criterio de parada tiene IC. Regla de parada: el k más pequeño cuya media está a menos de un error estándar del mejor (regla 1-SE de Breiman), es decir, el modelo más simple estadísticamente indistinguible del mejor.
3. **Estabilidad** (Meinshausen y Bühlmann, 2010): se repite una regresión logística con penalización L1 en 50 submuestras de la mitad de las fotos y se cuenta con qué frecuencia se elige cada característica. Una característica elegida en más del 70 % de las submuestras es robusta a qué fotos tocaron.
4. **PCA:** cuántas componentes explican el 95 % de la varianza y cómo se ven las clases en las dos primeras.

## 4.6 Representaciones que pasan al modelado

La ruta clásica y la CNN se comparan sobre la misma partición y con las mismas métricas, y se dejan varias representaciones de la misma imagen:

| Representación | Contenido | Para qué |
|---|---|---|
| `R1_seleccion` | las k características de la selección hacia adelante (regla 1-SE) | modelo compacto e interpretable |
| `R2_completa` | todas las características escalares que pasaron el control de calidad | ¿la selección pierde información? |
| `R3_hog` | HOG reducido con PCA al 95 % de la varianza | descriptor denso no diseñado a mano |
| `R4_cnn` | la imagen normalizada a `tam_cnn` px (notebook 004) | aprendizaje de características |

## 4.7 Conclusiones de la extracción y selección

Guía de lo que debe decir cada punto con los números de la ejecución:

1. **Matriz final:** cuántas características hay por familia, qué porcentaje de recortes tiene máscara vacía en C y en U, y qué implica (la máscara vacía ya es información).
2. **Las más discriminantes:** las 5 primeras con su δ y AUC univariada. En la corrida de verificación encabezaban la asimetría del histograma (δ ≈ [−0,37]: la grieta añade una cola oscura) y la longitud del eje mayor y el Feret de la componente mayor (δ ≈ [0,35]). Ninguna sola supera un AUC de [0,69], así que se justifica combinar.
3. **Dependencia del dominio** (gráfico η² clase vs η² superficie): las de forma tienen η² de clase ≈ [0,06–0,08] con η² de superficie ≈ [0,13–0,15]; las de respuesta lineal y primer orden dependen mucho más de la superficie (η² ≈ [0,3–0,4]). Las segundas son candidatas a fallar en la generalización cruzada.
4. **ICC por foto:** qué familias dependen más de la adquisición.
5. **Redundancia:** cuántos grupos con |ρ| ≥ 0,9 hay (las GLCM a distintas distancias y Sobel/Prewitt suelen ser casi idénticas).
6. **Selección hacia adelante:** k elegido con la regla 1-SE, exactitud balanceada en validación cruzada con IC, y desde qué paso las mejoras dejan de ser significativas (t corregida, Holm). La lista de características sobrevivientes es interpretable y es un resultado en sí.
7. **Estabilidad:** cuántas de las elegidas tienen frecuencia ≥ 70 % en las submuestras L1. Las inestables son las primeras a cuestionar.
8. **PCA:** cuántas componentes explican el 95 % y si C y U se separan en el plano PC1–PC2 (normalmente se solapan: el problema no es lineal en 2D).

---

# 5. 004 · Modelado: clasificadores clásicos, desbalance, representaciones y CNN

Con las características del notebook 003 se entrenan y comparan clasificadores clásicos, se comparan tres estrategias contra el desbalance y se entrena una CNN. Todo se mide con validación cruzada de 5 pliegues agrupada por foto, solo sobre entrenamiento. La prueba retenida no se toca aquí; se usa una sola vez en el notebook 005.

Hay dos versiones de este notebook con el mismo texto. `004_modelado_50epo.ipynb` entrena la CNN con 50 épocas y difiere solo en dos puntos del desbalance: el submuestreo se describe sin separar por superficie (pierde cerca del 70 % de los datos) y los pesos son n_U/n_C globales (`pos_weight` en la CNN). Abajo va la versión de `004_modelado.ipynb`, con el balanceo por superficie.

**Mapa del notebook**

| # | Sección |
|---|---|
| 0 | Configuración, datos y protocolo |
| 1 | Métricas y por qué |
| 2 | Línea base: regla de un umbral |
| 3 | Experimento de desbalance: 3 clasificadores × 4 estrategias, ANOVA con bloques |
| 4 | Comparación de clasificadores (LR, árbol, KNN, SVM, RF, AdaBoost, bagging, subespacios aleatorios): Friedman–Nemenyi y t corregida |
| 5 | Comparación de representaciones (selección, completa, HOG): ANOVA modelo × representación |
| 6 | Fuga de información medida: partición por recorte vs por foto |
| 7 | CNN con la misma partición |
| 8 | Modelos finales y artefactos para el notebook 005 |

## 5.0 Protocolo de validación

- **Pliegues:** los 5 de `fold_cv` del notebook 002, agrupados por foto. En cada iteración se entrena con 4 pliegues y se evalúa en el quinto. Todo lo que aprende de los datos (estandarización, PCA, submuestreo, umbral) se ajusta dentro del pliegue de entrenamiento, con `Pipeline`.
- **Hiperparámetros:** rejillas pequeñas y justificadas, evaluadas con los mismos pliegues. Como la elección de hiperparámetros usa los mismos pliegues que el reporte, el puntaje del mejor es ligeramente optimista. Esto afecta a todos los modelos por igual (la comparación es justa) y la cifra sin sesgo sale de la prueba retenida (005).
- **Costo:** el SVM con kernel RBF escala aproximadamente entre n² y n³. Se entrena con una submuestra estratificada de `N_SVM` recortes por pliegue, y su efecto se ve en la prueba.
- **Registro:** cada combinación guarda sus métricas por pliegue en `salidas/modelado/cv_scores.csv` y sus probabilidades fuera de pliegue (OOF) para el notebook 005.

## 5.1 Métricas

Con 15 % de grietas, un clasificador que diga siempre "sin grieta" tiene 85 % de exactitud y no sirve para nada. Por eso se usan:

| Métrica | Fórmula | Por qué |
|---|---|---|
| **Exactitud balanceada** (principal) | (sensibilidad + especificidad)/2 | No depende de la prevalencia |
| Sensibilidad (recall de C) | TP/(TP+FN) | En inspección, no ver una grieta es el error caro |
| Especificidad | TN/(TN+FP) | Cada falso positivo es un parche que el inspector revisa en vano |
| Precisión de C | TP/(TP+FP) | De lo que el sistema marca, cuánto es grieta |
| **F1 de C** | 2·P·R/(P+R) | Resume precisión y sensibilidad de la clase rara |
| MCC | correlación entre predicción y realidad | Usa las cuatro celdas; robusta al desbalance |
| AUC-ROC | área bajo sensibilidad vs 1 − especificidad | Calidad del ordenamiento, independiente del umbral |
| **AP** (área precisión-sensibilidad) | promedio de precisión | Más informativa que el AUC-ROC con clases desbalanceadas |

## 5.2 Línea base: una sola característica y un umbral

Antes de cualquier clasificador se fija el piso: la mejor regla de un umbral sobre una característica (la primera elegida por la selección hacia adelante). Un modelo que no supere esta línea base con diferencia significativa no justifica su complejidad.

## 5.3 Experimento de desbalance

Se comparan tres formas de tratar el desbalance, más la referencia sin tratamiento:

| Estrategia | Qué hace | Costo |
|---|---|---|
| `ninguna` | entrena con la distribución real (15 % C) | referencia |
| `submuestreo` | descarta al azar recortes U del pliegue de entrenamiento hasta 1:1 dentro de cada superficie | pierde cerca del 80 % de los recortes U (más en pavimento) |
| `pesos` | pondera cada recorte con w = n_s/(2·n_clase,s), calculado dentro de su superficie s (cada superficie corrige su propio desbalance y conserva su peso total n_s) | ninguno |
| `umbral` | entrena sin tratamiento y mueve el umbral de probabilidad al que maximiza la exactitud balanceada (elegido con los pliegues distintos al evaluado) | ninguno |

Se cruzan con tres clasificadores de familias distintas (lineal, kernel y ensamble): regresión logística, SVM RBF y Random Forest, sobre la representación R1. Es un diseño factorial 3 × 4 con el pliegue como bloque (las 12 combinaciones se evalúan en los mismos 5 grupos de fotos), y se analiza con un ANOVA de dos vías con bloques:

`exactitud_bal ~ modelo + estrategia + modelo:estrategia + pliegue`

La interacción responde si la mejor estrategia depende del clasificador.

## 5.4 Comparación de clasificadores

Con la representación R1 y la estrategia elegida se comparan los clasificadores, cada uno con una rejilla pequeña de hiperparámetros (el mejor valor por exactitud balanceada en validación cruzada):

| Clasificador | Hiperparámetros explorados |
|---|---|
| Regresión logística | C ∈ {0,01; 0,1; 1; 10} |
| Árbol de decisión | profundidad ∈ {4, 8, 12} |
| KNN | k ∈ {5, 15, 31} (distancia ponderada) |
| SVM RBF | C ∈ {1, 10}, γ ∈ {scale, 0,02} |
| Random Forest | max_features ∈ {sqrt, 0,4}, hojas mínimas ∈ {1, 5} |
| AdaBoost | tasa ∈ {0,3; 1,0}, árboles de profundidad 2 |
| Bagging de árboles | 100 árboles completos |
| Subespacios aleatorios | 100 árboles, cada uno con el 50 % de las características |

Luego se comparan con la prueba de Friedman (bloques = pliegues; con 5 bloques la prueba es conservadora) y con la t corregida de Nadeau-Bengio del mejor contra cada uno. Es la prueba recomendada para comparar dos modelos con validación cruzada, porque la t de Student ingenua subestima la varianza al solaparse los conjuntos de entrenamiento.

## 5.5 Comparación de representaciones

¿Cuánto aporta la selección de características? ¿Un descriptor denso como HOG supera a los descriptores diseñados? Se cruzan las representaciones con tres clasificadores (LR, SVM RBF, RF) en un diseño con bloques y se analiza con ANOVA:

- **R1:** selección hacia adelante (003).
- **R2:** todas las características escalares.
- **R3:** HOG reducido con PCA al 95 % de varianza (la PCA se ajusta dentro de cada pliegue de entrenamiento).
- **R1+R3:** concatenación, para ver si son complementarias.

## 5.6 Fuga de información medida

El mismo modelo (Random Forest, R1, estrategia elegida) se evalúa con dos particiones de 5 pliegues: agrupada por foto (la del proyecto) y aleatoria por recorte (`StratifiedKFold`). La diferencia es la inflación por fuga, es decir, cuánto se engañaría uno al partir al azar. Se prueba con la t corregida pareada por pliegue y se reporta su IC.

## 5.7 CNN con la misma partición

Arquitectura adaptada a una imagen en gris:

| Etapa | Salida (entrada de `tam_cnn` px) | Función |
|---|---|---|
| Entrada gris normalizada (002) | 1 × T × T | píxeles en [0, 1] |
| Conv 3×3, 32 + ReLU + MaxPool 2 | 32 × T/2 × T/2 | bordes y contrastes locales |
| Conv 3×3, 64 + ReLU + MaxPool 2 | 64 × T/4 × T/4 | combina patrones locales |
| Conv 3×3, 128 + ReLU + MaxPool 2 | 128 × T/8 × T/8 | patrones más complejos (tramos de grieta) |
| Flatten + Dense 128 + ReLU | 128 | clasificación intermedia |
| Dropout 0,5 + salida sigmoide | 1 | probabilidad de grieta |

**Decisiones y por qué**

- **Resolución:** `tam_cnn` elegida en el 002 (la menor que no pierde separabilidad de forma significativa).
- **Desbalance:** pérdida BCE ponderada por recorte con `pesos_por_superficie` (la misma estrategia de pesos, por superficie) y umbral de 0,5.
- **Aumento de datos:** reflexiones y rotaciones de 90°, que no cambian la etiqueta. No se usa zoom porque cambiaría el ancho aparente de la grieta.
- **Parada temprana:** hasta `EPOCAS` épocas, se guarda el modelo con mejor AUC en un pliegue de validación interna distinto del evaluado. Así la validación no se usa a la vez para detener y para reportar.
- **Validación cruzada:** para el pliegue k se entrena con 3 pliegues, se detiene con el pliegue (k+1) mod 5 y se evalúa en k. Así la CNN tiene 5 puntajes comparables uno a uno con los de los clasificadores clásicos.
- **CPU:** cada época usa una muestra aleatoria de `MUESTRAS_EPOCA` recortes del entrenamiento (todas las grietas tienen la misma probabilidad de entrar que en la distribución real). Con GPU o MPS (Mac) se puede subir.

## 5.8 Resumen de la validación cruzada y modelos finales

Se reentrenan con todo el entrenamiento los candidatos que pasan al notebook 005:

- el mejor clasificador clásico con R1 y la estrategia elegida,
- Random Forest y SVM con R1,
- el mejor modelo con HOG (R3),
- la CNN (entrenada con 4 pliegues y parada temprana en el quinto),
- y, para la tabla de generalización cruzada, el mejor clasificador clásico reentrenado por superficie.

El umbral de los modelos con estrategia `umbral` se fija con todas las predicciones OOF.

## 5.9 Conclusiones del modelado

Guía de lo que debe decir cada punto con los números de la ejecución:

1. **Línea base:** exactitud balanceada de la regla de un umbral. Todo modelo se compara contra ella.
2. **Desbalance:** qué estrategia gana, si la diferencia contra "ninguna" es significativa (t corregida, Holm) y si la interacción modelo × estrategia es significativa (¿la mejor estrategia depende del clasificador?). Reportar también el costo del submuestreo en datos descartados.
3. **Clasificadores:** ranking por exactitud balanceada con IC, resultado de Friedman y qué modelos no se distinguen del mejor (t corregida). Los ensambles de árboles suelen ganar por sus fronteras no lineales y porque capturan interacciones entre características de forma y textura.
4. **Representaciones:** η² de la representación y de la interacción. ¿La selección (R1) pierde frente a todas las características (R2)? ¿HOG solo, o combinado, aporta?
5. **Fuga:** cuánto infla la partición aleatoria cada métrica y con qué significancia. Es la cifra que justifica la partición por foto.
6. **CNN:** curvas de aprendizaje, puntaje en validación cruzada y diferencia con el mejor clásico (t corregida). Discutir la relación entre cantidad de datos, costo de CPU y desempeño.

---

# 6. 005 · Evaluación final en la prueba retenida y análisis de resultados

Este es el único notebook que usa el conjunto de prueba (cerca del 20 % de las fotos, separadas por foto en el notebook 002). Aquí se presentan los resultados y métricas y se hace el análisis y las conclusiones.

**Mapa del notebook**

| # | Sección |
|---|---|
| 0 | Configuración y predicción en prueba (una sola vez) |
| 1 | Cuadro comparativo de métricas con IC al 95 % por bootstrap de fotos |
| 2 | Curvas ROC y precisión-sensibilidad |
| 3 | Matrices de confusión global y por superficie |
| 4 | ¿Las diferencias entre modelos son reales? McNemar y bootstrap pareado por fotos |
| 5 | Validación cruzada vs. prueba: ¿hubo optimismo? |
| 6 | Desempeño por superficie y prueba de homogeneidad de errores |
| 7 | Tabla de generalización cruzada entre superficies |
| 8 | Calibración de probabilidades |
| 9 | Punto de operación para inspección: sensibilidad objetivo |
| 10 | Análisis de errores: galerías y qué distingue a un falso positivo o negativo |
| 11 | Importancia de las características |
| 12 | Costo computacional |
| 13 | Conclusiones finales |

**Por qué bootstrap por fotos.** Los recortes de una misma foto no son independientes (ICC del 001). Un IC que remuestrea recortes sería demasiado estrecho. Aquí se remuestrean las 47 fotos de prueba con reemplazo y con cada remuestreo se recalcula la métrica (bootstrap por conglomerados, 1 000 réplicas).

## 6.0 Predicción en prueba

Se calculan las probabilidades de cada modelo final sobre la prueba. Además se define de antemano, sin mirar la prueba, un ensamble por votación suave: el promedio de las probabilidades del mejor clasificador clásico y de la CNN. Combina un modelo de características diseñadas con uno de características aprendidas, que deberían equivocarse en casos distintos.

## 6.1 Cuadro comparativo de métricas en prueba

Cada celda es valor [IC 95 %], con IC por bootstrap de fotos. Las columnas van en este orden: primero la métrica principal (exactitud balanceada), luego las dos caras del error (sensibilidad y especificidad), luego las métricas de la clase con grieta (precisión, F1) y al final las que no dependen del umbral (AUC-ROC, AP).

## 6.2 Curvas ROC y precisión-sensibilidad

La ROC muestra el compromiso entre sensibilidad y especificidad al mover el umbral. Con 15 % de positivos, la curva precisión-sensibilidad es más honesta: una especificidad de 0,9 parece buena, pero con 6 sanos por cada grieta significa que la mitad de las alarmas pueden ser falsas. La línea horizontal de la curva PR es la prevalencia, que es el AP de un clasificador al azar.

## 6.3 Matrices de confusión

Global y por superficie, en conteos y normalizadas por fila (la diagonal normalizada es la sensibilidad para C y la especificidad para U). Se muestran el mejor modelo de la tabla y la CNN.

## 6.4 ¿Las diferencias entre modelos son estadísticamente reales?

Dos pruebas complementarias, ambas pareadas (los modelos se evalúan sobre las mismas imágenes):

1. **McNemar** (Dietterich, 1998): solo mira los recortes donde los dos modelos discrepan. H₀: ambos se equivocan con la misma frecuencia. Trata los recortes como independientes, así que es algo liberal; se ajusta por Holm.
2. **Bootstrap pareado por fotos:** con los mismos remuestreos de fotos de la sección 6.1 se calcula la diferencia de exactitud balanceada y de AUC entre el mejor modelo y cada uno de los demás. Si el IC 95 % de la diferencia excluye el 0, la diferencia es significativa respetando la dependencia entre recortes. Es la prueba principal.

## 6.5 Validación cruzada vs. prueba

Si la exactitud balanceada en prueba cae dentro del rango de la validación cruzada, el protocolo del 004 estimó bien el desempeño. Una caída grande indicaría sobreajuste en la elección de hiperparámetros o que las fotos de prueba son más difíciles.

## 6.6 Desempeño por superficie

Dos análisis:

1. Métricas del mejor modelo por superficie con IC por fotos.
2. **¿La tasa de error depende de la superficie?** Regresión logística del acierto con superficie × clase como factores (equivalente a un ANOVA para una respuesta binaria) y prueba de razón de verosimilitudes de cada término. La interacción dice si la superficie afecta distinto a la sensibilidad y a la especificidad. Como los errores de una foto están correlacionados, se usan errores estándar agrupados por foto.

## 6.7 Tabla de generalización cruzada

El mejor clasificador clásico se entrena con una sola superficie (filas) y se evalúa en la prueba de cada superficie (columnas). La diagonal es el desempeño "en casa"; fuera de la diagonal está la transferencia a un concreto nunca visto. La última fila es el modelo entrenado con las tres.

La caída por transferencia (diagonal menos fuera de diagonal) se estima con su IC por bootstrap de fotos. Si es grande, el modelo aprende la textura de cada superficie más que la grieta, lo que ya anticipaban el η² de la superficie y la interacción en los ANOVA del 001 y del 003.

## 6.8 Calibración

¿Una probabilidad de 0,7 significa que 7 de cada 10 de esos recortes tienen grieta? El diagrama de fiabilidad lo muestra y la puntuación de Brier (error cuadrático medio de la probabilidad) lo resume. Los modelos entrenados con pesos de clase o submuestreo sobreestiman la probabilidad de grieta por diseño (vieron una prevalencia artificial del 50 %), así que se espera la curva por debajo de la diagonal. Eso no afecta la decisión, pero impide leer la salida como probabilidad real sin recalibrar.

## 6.9 Punto de operación para inspección

En una inspección real se fija primero cuántas grietas se acepta perder. Si el objetivo es sensibilidad ≥ 0,90 (perder a lo sumo 1 de cada 10 grietas), el umbral se elige con las probabilidades fuera de pliegue del entrenamiento (004) y se aplica a la prueba sin cambiarlo. Así se ve qué especificidad y qué carga de revisión (fracción de parches que el inspector debe mirar) cuesta esa sensibilidad.

## 6.10 Análisis de errores

### Galerías

Se muestran los errores más "seguros" del mejor modelo: falsos positivos con mayor probabilidad (el modelo estaba seguro de ver una grieta) y falsos negativos con menor probabilidad. Conectan la métrica con la imagen y explican la diferencia entre modelos.

### ¿Qué distingue a un error?

Se compara la distribución de algunas características interpretables entre falsos positivos y verdaderos negativos (¿qué hace que un parche sano parezca agrietado?) y entre falsos negativos y verdaderos positivos (¿qué grietas se escapan?), con δ de Cliff, IC y FDR. Por ejemplo, si los falsos positivos tienen una alineación con los ejes alta, son juntas. Si los falsos negativos tienen poca respuesta lineal, son grietas muy finas o de bajo contraste.

## 6.11 Importancia de las características

Importancia por permutación sobre la prueba: cuánto cae la exactitud balanceada si se baraja una característica (rompe su relación con la etiqueta y deja las demás intactas). Se repite 10 veces para tener la dispersión. A diferencia de la importancia por impureza del Random Forest, no favorece a las variables con muchos valores distintos.

## 6.12 Costo computacional

Tiempo de inferencia por imagen, sin contar la extracción de características ni el preprocesamiento, que son comunes a los clásicos.

## 6.13 Conclusiones finales

Guía para escribir las conclusiones con los números de las secciones 6.1 a 6.12:

**Qué se hizo.** Un párrafo con la cadena completa: partición por foto → expansión p1–p99 + mediana + realce lineal → unas 70 características interpretables + HOG → selección hacia adelante → 8 clasificadores, 4 estrategias de desbalance y una CNN, comparados con validación cruzada agrupada y evaluados una sola vez en 47 fotos retenidas.

**Resultados.**

1. Mejor modelo y su exactitud balanceada, sensibilidad, especificidad y F1 de C con IC por fotos.
2. Si la diferencia con el segundo es significativa (bootstrap pareado por fotos). Si el IC de la diferencia incluye 0, los modelos son equivalentes con estos datos.
3. Clásico vs CNN vs votación: si la combinación mejora, los modelos se equivocan en casos distintos.

**Por qué difieren.**

4. Por superficie: dónde falla más y si la prueba lo confirma. Relacionarlo con la textura del pavimento y el bajo contraste de tableros y muros.
5. Generalización cruzada: caída al cambiar de superficie, con su IC, conectada con el η² de superficie e interacción de los ANOVA del 001 y del 003.
6. Errores: qué son los falsos positivos (juntas, bordes, sombras, poros alineados) y los falsos negativos (grietas finas, baja respuesta lineal), con el δ de Cliff que lo respalda.
7. Validación cruzada vs prueba: si hubo optimismo.

**Mejores opciones y recomendación.** Qué modelo usar y con qué umbral para una inspección (sensibilidad ≥ 0,90 y cuántos parches tendría que revisar el inspector).

**Inconvenientes y limitaciones.** Etiquetas a nivel de recorte (no hay máscaras de píxel); dependencia entre recortes de una foto (230 fotos efectivas); SVM entrenado con submuestra; CNN entrenada en CPU con muestreo por época; calibración de probabilidades sesgada por los pesos de clase.

**Trabajo futuro.** Recalibración (Platt o isotónica), aumento con juntas sintéticas como negativos difíciles, transferencia de aprendizaje, y evaluación sobre fotos completas reconstruidas como en W7069.

---

# 7. 006 · Redes preentrenadas: ResNet y SAM frente a la caracterización clásica

Los notebooks 001 a 005 construyeron una ruta clásica (preprocesamiento, 72 características interpretables y clasificadores) y una CNN propia entrenada desde cero, y las evaluaron con el mismo protocolo: partición por foto (183 fotos de entrenamiento, 47 de prueba), validación cruzada de 5 pliegues agrupada por foto, balanceo por superficie e intervalos de confianza remuestreando fotos.

Este notebook agrega dos redes preentrenadas con millones de imágenes y pregunta si su conocimiento previo mejora lo ya obtenido, y qué ven que no vean las 72 características:

- **ResNet** (He et al., 2016), preentrenada en ImageNet, usada de dos formas: como extractor congelado (sus 512 activaciones de la penúltima capa más un clasificador lineal) y con ajuste fino (fine-tuning) sobre la misma imagen de 96 px que usó la CNN propia.
- **SAM**, Segment Anything Model (Kirillov et al., 2023), usada de dos formas: su codificador de imagen (ViT) como extractor de características, y su decodificador de máscaras guiado por los puntos de mayor respuesta del realce lineal del 002, para obtener una segmentación de la grieta sobre la que se miden las mismas características de forma del 003.

Todo se hace con los mismos recortes, la misma partición, los mismos pliegues, la misma estrategia de balanceo y las mismas pruebas estadísticas que el 004 y el 005, para que la comparación sea justa. La prueba retenida se usa una sola vez, en la sección 7.6.

**Mapa del notebook**

| # | Sección | Pregunta |
|---|---|---|
| 0 | Configuración, datos y protocolo | |
| 1 | Modelos de referencia (004/005) con sus números vigentes | ¿Contra qué se compara? |
| 2 | ResNet como extractor congelado + clasificador lineal | ¿Sirven las características de ImageNet para grietas? ¿Imagen original o preprocesada? |
| 3 | ResNet con ajuste fino (misma entrada que la CNN propia) | ¿Cuánto aporta el preentrenamiento frente a entrenar desde cero? |
| 4 | SAM: embeddings del codificador y segmentación guiada de la grieta | ¿La máscara de SAM es mejor que la máscara morfológica del 002? |
| 5 | Redes vs las 72 características | ¿Qué propiedades codifican las redes? ¿Su variabilidad se parece a la de las características? |
| 6 | Evaluación única en la prueba retenida | Tabla comparativa, pruebas pareadas por foto, matrices de confusión, superficies, generalización cruzada |
| 7 | Costo computacional | |
| 8 | Conclusiones | |

### Antes de ejecutar

1. **Dependencias nuevas** (además de `requirements.txt`): `torchvision` (ResNet y sus pesos) y `transformers` (SAM). Se instalan con `pip install torchvision transformers`.
2. **Pesos preentrenados** (se descargan solos la primera vez y quedan en caché):
   - ResNet-18 ImageNet (`ResNet18_Weights.IMAGENET1K_V1`, 45 MB) desde `download.pytorch.org/models/`, caché en `~/.cache/torch/hub/checkpoints/`.
   - SAM ViT-B (`facebook/sam-vit-base`, 375 MB), el SAM oficial más pequeño, desde `huggingface.co/facebook/sam-vit-base`, caché en `~/.cache/huggingface/hub/`. Alternativa más liviana compatible con la misma clase `SamModel`: `Zigeng/SlimSAM-uniform-50` (SAM ViT-B podado, unas 10 veces menos parámetros).
3. **Requisitos previos:** haber ejecutado 002, 003, 004 y 005. Este notebook lee `salidas/particion.csv`, `caracteristicas.csv.gz`, `seleccion_caracteristicas.json`, `modelado/modelos_finales.joblib`, `modelado/cnn_final.pt`, `modelado/cv_scores.csv`, `cache_cnn_96.npy` y `caracteristicas_analisis/resumen_variabilidad.csv`.
4. **Tiempo** (Mac con MPS, orientativo): embeddings de ResNet-18 para los 56 092 recortes, de 5 a 10 minutos por tipo de entrada; ajuste fino, de 20 a 40 minutos (6 entrenamientos). SAM es lo más costoso (el codificador trabaja a 1024×1024): la celda de velocidad proyecta el tiempo antes de lanzarlo. Por eso SAM se aplica a una submuestra estratificada (`N_SAM_ENT`, `N_SAM_PRU`), y los modelos de referencia se evalúan también sobre esa submuestra para que la comparación sea pareada. Los resultados intermedios se guardan en `salidas/redes_preentrenadas/` y una segunda ejecución los reutiliza (`RECALCULAR = False`). La extracción de SAM se guarda por bloques: si se interrumpe, continúa donde quedó.

## 7.0 Protocolo (el mismo del 004 y el 005)

- **Pliegues:** los 5 de `fold_cv`, agrupados por foto. Todo lo que aprende de los datos (estandarización, PCA, regresión) se ajusta dentro del pliegue de entrenamiento. Los hiperparámetros (C del clasificador lineal) se eligen con la media de la validación cruzada, nunca con la prueba. Como en el 004, eso hace el puntaje del elegido ligeramente optimista, y la cifra sin sesgo es la de la prueba.
- **Balanceo por superficie:** cada superficie corrige su propio desbalance con su razón n_U/n_C. Con `ESTRATEGIA_006 = 'pesos'` cada recorte pesa w = n_s / (2·n_clase,s) dentro de su superficie s (el peso medio de cada superficie es 1, así ninguna impone su desbalance a las otras). Las funciones son las mismas del 004.
- **Comparación en validación cruzada:** mismos pliegues, ANOVA con el pliegue como bloque, Friedman-Nemenyi y t corregida de Nadeau-Bengio.
- **Comparación en prueba:** IC 95 % por bootstrap de fotos (1 000 réplicas, los mismos remuestreos para todos los modelos, así las diferencias son pareadas) y McNemar con corrección de Holm.
- **SAM y la submuestra:** SAM se procesa sobre una submuestra estratificada por superficie × clase (misma prevalencia que el conjunto completo). Su validación cruzada usa los mismos pliegues restringidos a la submuestra, y en prueba todos los modelos se comparan sobre los mismos recortes de la submuestra de prueba.

## 7.1 Modelos de referencia con sus números vigentes

Se recalculan las probabilidades en prueba de los modelos finales guardados por el 004 (igual que en el 005), en vez de copiar las cifras del 005: si el 004 se volvió a ejecutar después del 005 (por ejemplo, la versión de 50 épocas de la CNN), los números vigentes son estos. La celda avisa si difieren de `salidas/evaluacion/metricas_prueba_ic.csv`.

También se cargan las métricas por pliegue de la validación cruzada del 004 (`cv_scores.csv`), que usan los mismos pliegues, para compararlas pliegue a pliegue con los modelos nuevos.

**Nota sobre `03_redes_CNN` (ResNet-18, exactitud balanceada 0,862).** Ese experimento usó otra partición (aleatoria por recorte, sin agrupar por foto), así que no es comparable con estas cifras: el 004 mostró que partir por recorte infla las métricas porque recortes de la misma foto quedan a ambos lados. Aquí la ResNet se evalúa con la partición por foto, y la diferencia entre ambas cifras es una medida más del efecto de la fuga.

## 7.2 ResNet como extractor congelado

La ResNet preentrenada se usa sin modificar: cada recorte pasa por la red hasta la penúltima capa (después del global average pooling) y se obtiene un vector de 512 números. Encima se entrena solo un clasificador lineal (regresión logística con balanceo por superficie). Es la prueba más directa de si lo que la red aprendió en ImageNet sirve para grietas: si un modelo lineal separa C de U con esos vectores, la información ya está en ellos (linear probe).

Se prueban dos entradas:

| Entrada | Qué recibe la red | Por qué |
|---|---|---|
| `rgb` | el recorte original en color | es el tipo de imagen con el que se preentrenó la red |
| `prep` | la imagen gris normalizada del 002 (expansión por percentiles + mediana), repetida en los 3 canales | la misma entrada de las características y de la CNN propia; quita la variabilidad de iluminación medida en el 001 |

En ambos casos el recorte de 256 px se lleva a 224 px y se normaliza con la media y la desviación de ImageNet.

### Clasificador lineal sobre los embeddings y comparación con las 72 características

Todos se comparan con el mismo clasificador lineal (regresión logística, C elegido por validación cruzada) y el mismo balanceo, para que la diferencia se deba solo a la representación:

- **R2:** las 72 características del 003.
- **ResNet `rgb`** y **ResNet `prep`:** los 512 embeddings.
- **R2 + ResNet:** concatenación. Si supera a ambos por separado, las dos representaciones son complementarias (la red ve algo que las características no miden y viceversa).

### ¿Las diferencias son reales?

Diseño de un factor (representación) con el pliegue como bloque: `exactitud_bal ~ representación + pliegue`. Con 5 pliegues la potencia es baja, así que se acompaña con la t corregida de Nadeau-Bengio de cada par relevante.

## 7.3 ResNet con ajuste fino

Ahora se reentrena toda la ResNet para la tarea de grietas, partiendo de los pesos de ImageNet. Para aislar el efecto del preentrenamiento y la arquitectura, todo lo demás es idéntico a la CNN propia del 004:

| Elemento | CNN propia (004) | ResNet ajustada |
|---|---|---|
| Entrada | gris normalizada del 002, `tam_cnn` px (caché `cache_cnn_96.npy`) | la misma, repetida en 3 canales y normalizada como ImageNet |
| Pesos iniciales | aleatorios | ImageNet |
| Pérdida | BCE ponderada con `pesos_por_superficie` | igual |
| Aumento de datos | rotaciones de 90° y reflexiones | igual |
| Parada temprana | AUC en el pliegue (k+1) mod 5 | igual |
| Muestras por época | `MUESTRAS_EPOCA` | `MUESTRAS_EPOCA_FT` |
| Optimizador | Adam, lr 1e-3 | AdamW, lr 1e-4 (tasa baja para no destruir lo preentrenado) |

Así cada uno de los 5 pliegues da un puntaje comparable uno a uno con el de la CNN propia y los clasificadores del 004.

## 7.4 SAM: codificador de imagen y segmentación guiada de la grieta

SAM tiene tres partes: un codificador de imagen (ViT, la parte costosa: lleva la imagen a 1024×1024 y produce un mapa de 256 canales de 64×64), un codificador de indicaciones (puntos o cajas) y un decodificador de máscaras liviano. Se aprovechan dos salidas:

1. **Embeddings.** Del mapa 256×64×64 se obtienen tres resúmenes de 256 números: promedio global, máximo global y promedio dentro de la máscara que SAM segmentó (lo que la red ve en la zona candidata a grieta). En total, 768 dimensiones.
2. **Segmentación guiada por la caracterización.** SAM no sabe qué es una grieta, así que hay que indicárselo. La indicación sale del propio trabajo: los `K_PUNTOS` máximos del realce morfológico lineal del 002 (la respuesta que mejor separó C de U), separados al menos 24 px, como puntos positivos. De las 3 máscaras candidatas que devuelve SAM se toma la de mayor calidad predicha (`iou_scores`). Sobre esa máscara se calculan las mismas 21 características de forma del 003 (`lib_grietas.caracteristicas.forma`), más el contraste dentro y fuera, la respuesta lineal media dentro de la máscara y el coeficiente de Dice con la máscara morfológica del 002.

La pregunta de fondo es si SAM delimita mejor la grieta que el umbral sobre el realce. Si lo hace, sus descriptores de forma deberían discriminar mejor C de U que los del 003.

### Velocidad, extracción y visualización

Se mide la velocidad y se proyecta el tiempo total. La extracción se guarda por bloques y, si se interrumpe, continúa donde quedó. Para cada superficie se muestran dos recortes con grieta y dos sin grieta: imagen, puntos de la indicación, máscara morfológica del 002 (rojo) y máscara de SAM (verde).

### ¿SAM y la máscara morfológica coinciden? ¿Qué máscara discrimina mejor?

1. **Coincidencia:** Dice entre ambas máscaras por superficie y clase, con ANOVA de dos vías sobre rangos (Conover-Iman, porque Dice no es normal): `Dice ~ superficie * clase`. Si la coincidencia es mayor en C que en U, ambos métodos encuentran la misma estructura cuando hay grieta y difieren cuando segmentan textura.
2. **Discriminación:** δ de Cliff (C vs U) de cada característica de forma calculada sobre la misma submuestra con la máscara del 002 (columnas `forma_*`) y con la de SAM (`sam_forma_*`). La prueba de rangos con signo de Wilcoxon, pareada por característica, contrasta si |δ| es mayor con SAM.

### Clasificadores sobre la submuestra de SAM

Todos usan la misma submuestra y los mismos pliegues, para separar el efecto de la representación del efecto del tamaño de muestra (con 4 000 recortes cualquier modelo rinde menos que con 44 632):

| Modelo | Representación |
|---|---|
| LR · SAM embeddings | 768 dimensiones del codificador de SAM |
| RF · rasgos de la máscara SAM | las ~30 características de la máscara de SAM |
| RF · R1 (submuestra) | las 10 características seleccionadas del 003, misma submuestra (referencia) |
| RF · R1 + rasgos SAM | ¿la máscara de SAM agrega algo a la selección del 003? |
| LR · ResNet congelada (submuestra) | ResNet con la misma submuestra, para comparar los dos codificadores en igualdad |

## 7.5 Las redes frente a las 72 características

Las secciones anteriores miden cuánto aciertan las redes. Esta sección pregunta qué codifican, usando las mismas herramientas con que el 001 y el 003 analizaron las características.

### ¿Qué propiedades están contenidas en los embeddings?

Para cada una de las 72 características se ajusta una regresión ridge que la predice a partir de los embeddings, con validación cruzada por foto, y se reporta el R² fuera de pliegue. Un R² alto dice que la red "sabe" esa propiedad (brillo, textura GLCM, bordes, respuesta lineal, forma) aunque nadie se la enseñó. Las características se transforman antes a puntajes normales por rangos, para que los valores extremos no dominen el R².

Luego se cruza ese R² con lo que el 003 midió de cada característica (δ de Cliff entre C y U y η² de la superficie, archivo `resumen_variabilidad.csv`): ¿la red codifica mejor las características que discriminan grietas o las que describen el tipo de concreto?

### ¿Cuánto de los embeddings explican las 72 características?

Se resumen los embeddings con sus 20 primeras componentes principales (PCA ajustada en entrenamiento) y se predicen a partir de las 72 características. La varianza explicada, ponderada por la varianza de cada componente, dice qué fracción de lo que la red ve ya estaba medido por la caracterización clásica. El resto es información que las características no capturan, que puede ser útil (si R2 + ResNet supera a R2) o irrelevante para las grietas.

### Variabilidad de las representaciones aprendidas

El 003 ubicó cada característica en un plano: η² de la clase (¿separa C de U?) contra η² de la superficie (¿describe el tipo de concreto?), con ANOVA de dos vías sobre rangos, más el ICC por foto. Aquí se aplica el mismo análisis a las 10 primeras componentes principales de cada embedding y se dibujan sobre el mismo plano. Si las componentes de la red quedan más abajo y a la derecha, la red describe sobre todo la superficie, lo que anticipa problemas de generalización entre superficies.

## 7.6 Evaluación única en la prueba retenida

### Modelos finales

Se reentrenan con todo el entrenamiento (o toda la submuestra, para SAM) los modelos nuevos, con los hiperparámetros elegidos por validación cruzada. La ResNet ajustada final usa 4 pliegues para entrenar y el pliegue 0 para la parada temprana, igual que la CNN final del 004.

Además se define, antes de mirar la prueba, una votación suave ampliada: el promedio de las probabilidades del mejor clásico, la CNN propia y la ResNet ajustada. Su umbral es el promedio de los umbrales de los tres.

### Cuadro comparativo con IC 95 % por bootstrap de fotos

Mismo procedimiento del 005: se remuestrean las fotos de prueba con reemplazo (1 000 réplicas) y en cada réplica se recalculan todas las métricas. Los mismos remuestreos se usan para todos los modelos, así las diferencias son pareadas. Primero va la tabla sobre toda la prueba y después la tabla sobre la submuestra de SAM, donde todos los modelos (también los de referencia) se evalúan sobre los mismos recortes.

### ¿Las diferencias son reales?

Cada modelo nuevo se compara con cada referencia del 004 y el 005 (mejor clásico, Random Forest, CNN propia y la votación suave). Para cada par se calcula la diferencia de exactitud balanceada, F1 de C y AUC con su IC 95 % (mismos remuestreos de fotos), el p bootstrap bilateral y McNemar sobre los recortes donde los dos discrepan. Todos los p se ajustan por Holm dentro de cada tabla. El bootstrap por fotos es la prueba principal, porque respeta la dependencia entre recortes de una misma foto; McNemar trata los recortes como independientes y es más liberal.

### Matrices de confusión, global y por superficie

Para el mejor modelo nuevo sobre toda la prueba y para el mejor de la submuestra SAM, en conteos y normalizadas por fila (la diagonal es la sensibilidad para C y la especificidad para U).

### Comparación visual de los modelos

No ejecuta ningún modelo: usa las probabilidades de prueba ya calculadas (`PROB`). Todos los modelos se comparan sobre la submuestra SAM de prueba.

- **Izquierda:** un recorte por superficie y clase (el de mayor desacuerdo entre modelos). Debajo de cada recorte aparece la probabilidad de grieta que le da cada modelo, y se marcan los errores.
- **Derecha:** exactitud balanceada de cada modelo, global y por superficie.

### Desempeño por superficie

1. Métricas por superficie con IC por fotos, para el mejor modelo nuevo y las referencias.
2. Regresión logística del acierto con `modelo × superficie × clase` como factores, con errores estándar agrupados por foto y pruebas de Wald por término (el equivalente robusto de un ANOVA para una respuesta binaria). La interacción `modelo:superficie` responde si la diferencia entre la red y el mejor clásico cambia según la superficie.

### Tabla de generalización cruzada entre superficies

Ahora para la ResNet congelada: el clasificador lineal se entrena con los embeddings de una sola superficie (filas) y se evalúa en la prueba de cada superficie (columnas). Se compara con la misma tabla del mejor clásico (modelos `solo D/P/W` guardados por el 004). La caída por transferencia (diagonal menos fuera de la diagonal) se estima con IC por bootstrap de fotos, y la diferencia de caídas entre ambos modelos con los mismos remuestreos. Si la red tiene menos caída, su conocimiento previo la hace más robusta al cambio de concreto.

### Validación cruzada vs prueba

Si la exactitud balanceada en prueba cae dentro del rango de la validación cruzada, el protocolo estimó bien el desempeño también para los modelos nuevos.

## 7.7 Costo computacional

Tiempo por recorte y número de parámetros. Para los modelos sobre embeddings, el costo real es el de la red (extracción) más el del clasificador; para los clásicos no se incluye la extracción de las 72 características.

## 7.8 Tabla resumen y conclusiones

La tabla reúne, para cada modelo, la exactitud balanceada en validación cruzada (media de los 5 pliegues por foto) y en prueba con su IC, el F1 de C, el AUC, el AP y la diferencia con la votación suave del 005 con su IC pareado.

Guía de lo que debe responder cada punto con los números de la ejecución:

1. **Extractor congelado.** Exactitud balanceada de la regresión logística sobre ResNet frente a la misma regresión sobre las 72 características. ¿Qué entrada funcionó mejor, la original en color o la preprocesada del 002, y es significativa la diferencia (t corregida)? Si R2 + ResNet supera a ambos, las representaciones son complementarias.
2. **Ajuste fino.** ResNet ajustada frente a la CNN propia con la misma entrada, pliegue a pliegue: es la medida directa de cuánto aporta el preentrenamiento en ImageNet con unas 180 fotos de entrenamiento. Comentar las curvas de aprendizaje (¿converge en menos épocas?).
3. **SAM.** ¿La máscara de SAM coincide con la morfológica (Dice por superficie y clase, ANOVA)? ¿Sus descriptores de forma discriminan mejor (Wilcoxon sobre |δ|)? ¿Los rasgos de SAM agregan algo a R1? SAM se entrenó para segmentar objetos, y una grieta fina sobre textura rugosa es casi lo opuesto a un objeto: las galerías muestran si segmenta la grieta o regiones de textura.
4. **Qué codifican las redes.** Qué familias de características se pueden predecir desde los embeddings (R² por familia) y si la red codifica mejor las que discriminan grietas o las que describen la superficie (ρ de Spearman con |δ| y con η² de superficie). Qué fracción de la varianza de los embeddings explican las 72 características. En el plano η² clase vs η² superficie, ¿las componentes de las redes están más dominadas por la superficie que las características diseñadas?
5. **Prueba retenida.** Cuadro comparativo con IC, y para cada modelo nuevo si su diferencia con la votación suave, el mejor clásico y la CNN excluye el 0 en el bootstrap pareado por fotos (Holm). Si el IC incluye 0, con 47 fotos de prueba los modelos son equivalentes.
6. **Superficies y generalización.** Si la ventaja de la red depende de la superficie (interacción en la prueba de Wald) y si la red pierde menos al cambiar de concreto que el clasificador clásico (diferencia de caídas con IC).
7. **Costo.** Lo que cuesta cada punto de exactitud balanceada: parámetros y milisegundos por recorte, frente a un Random Forest sobre 10 características.
8. **Relación con `03_redes_CNN`.** La cifra de 0,862 de ese experimento usó una partición por recorte. Se compara con la ResNet de este notebook, que usa la partición por foto, y se relaciona con la inflación por fuga medida en el 004.

---

# 8. Anexo · Redes convolucionales (versión anterior)

Este notebook (`03_redes_CNN.ipynb`) es de una etapa anterior del proyecto. Usa otra partición (`splits.csv`) y se compara con un notebook clásico con HOG llamado "notebook 02" que ya no está en la carpeta. Sus cifras no son comparables con las de los notebooks 004 a 006 (ver la nota de la sección 7.1).

**Objetivo:** que la red aprenda las características directamente de las imágenes, en lugar de diseñarlas a mano (HOG), y compararla con la línea base clásica.

Se entrenan dos modelos en PyTorch:

| Modelo | Idea |
|---|---|
| **A. CNN propia** | Bloques `Conv2d → BatchNorm → ReLU → MaxPool`, entrenada desde cero |
| **B. Transferencia de aprendizaje (ResNet-18)** | Red preentrenada en ImageNet a la que solo se reajustan los pesos (fine-tuning) para grietas |

Se usan las mismas particiones (`splits.csv`, por foto) y las mismas métricas que el modelo clásico, con el umbral elegido en validación.

En GPU (Colab) o en Apple Silicon (MPS) cada época tarda unos pocos minutos. En CPU puede tardar mucho; en ese caso se usa `QUICK = True` para probar con una submuestra.

## 8.0 Preparar los datos (solo Google Colab)

Para ejecutar en Colab se suben a una carpeta de Drive:

- `SDNET2018.zip`
- `splits.csv`
- `clasico_test.csv` y `clasico_test_balanceado.csv` (opcionales, de la carpeta `resultados/`, para la tabla comparativa)

Se activa la GPU en Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU (T4). La primera celda monta Drive, copia el zip al disco local de Colab y lo descomprime, porque leer 56 000 imágenes sueltas desde Drive es muy lento. En un computador local esa celda no hace nada.

## 8.1 Datos

### Dataset, normalización y aumento de datos

- Las imágenes se leen del disco por lotes (no caben todas en memoria) y se convierten a tensores `canales × alto × ancho`.
- Se normalizan con la media y la desviación de ImageNet, que es lo que espera ResNet. Para la CNN propia también funciona bien.
- **Aumento de datos** (solo en entrenamiento): una grieta sigue siendo grieta si se voltea o rota, así que se aplican volteos, rotaciones de 90° y pequeños cambios de brillo y contraste. Esto multiplica la variedad de ejemplos, sobre todo de la clase minoritaria.

### Balanceo de clases

Se entrena con el mismo conjunto balanceado que los modelos clásicos (`train_balanceado`): submuestreo de la clase mayoritaria, es decir, todas las grietas de entrenamiento y la misma cantidad de imágenes sin grieta elegidas al azar en cada superficie. Así las clases quedan iguales (50/50) y la comparación entre clásico y redes es justa, porque todos los modelos ven las mismas imágenes.

- Como las clases están balanceadas, la pérdida es `CrossEntropyLoss` sin pesos.
- El aumento de datos da más variedad a las unas 12 000 imágenes de entrenamiento.
- Validación y prueba conservan la proporción real (cerca del 15 % de grietas). Como la red entrena con 50/50, sus probabilidades quedan infladas para la clase grieta, y por eso el umbral se ajusta en validación.

## 8.2 Funciones de entrenamiento y evaluación

Es el ciclo estándar (`zero_grad → forward → loss → backward → step`), con tres agregados:

1. Al final de cada época se calculan en validación el F1 y el AP, no solo la exactitud.
2. Se guardan los pesos de la mejor época según el AP en validación (parada temprana simple).
3. Un scheduler reduce gradualmente la tasa de aprendizaje (cosine annealing).

## 8.3 Modelo A: CNN propia

La CNN base tiene tres cambios, porque aquí las imágenes son mucho más grandes (224×224 en vez de 32×32):

- **Más bloques** (`channels=(32, 64, 128, 256)`): cada `MaxPool` reduce el tamaño a la mitad y el campo receptivo crece hasta cubrir grietas largas.
- **`BatchNorm2d`** después de cada convolución: estabiliza y acelera el entrenamiento.
- **`AdaptiveAvgPool2d(1)`** en lugar de `Flatten` directo: promedia cada mapa de características y la capa lineal queda pequeña (256 → 2). Así no importa dónde está la grieta dentro del parche.
- **`Dropout`** antes de la capa final para reducir el sobreajuste.

## 8.4 Modelo B: transferencia de aprendizaje con ResNet-18

Una red entrenada con millones de imágenes de ImageNet ya aprendió filtros generales (bordes, texturas, formas). Se reutilizan esos filtros y solo se cambia la última capa (de 1000 clases a 2). Después se reajustan todos los pesos con una tasa de aprendizaje pequeña (fine-tuning), para no borrar lo aprendido.

ResNet-18 tiene unos 11 M de parámetros y conexiones residuales, que permiten entrenar redes profundas. La primera ejecución descarga los pesos preentrenados (unos 45 MB).

## 8.5 Evaluación final en prueba y comparación con el modelo clásico

El umbral se elige en validación y se aplica sin cambios a prueba. Como referencia, las mismas predicciones y umbrales también se evalúan sobre `test_balanceado` (50/50), aunque la tabla principal es la de proporción real.

## 8.6 ¿Qué mira la red? Mapas de características y Grad-CAM

- **Mapas de características:** son las salidas de los filtros de la primera capa de la CNN propia.
- **Grad-CAM:** calcula qué zonas de la imagen hicieron subir el puntaje de "grieta". Usa los gradientes de la última capa convolucional y genera un mapa de calor. Si el modelo aprendió bien, el calor debe caer sobre la grieta, no sobre sombras o bordes.

## 8.7 Conclusiones (por completar con los números de la ejecución)

1. **CNN propia vs. ResNet-18:** la CNN propia (unos 1,2 M parámetros, desde cero) alcanzó F1 = ___, y ResNet-18 con fine-tuning F1 = ___. La transferencia de aprendizaje ___ porque ___.
2. **Clásico vs. redes:** frente al mejor modelo con HOG (F1 = ___), la mejor red mejora ___ puntos de F1 y ___ de AP. Las características aprendidas capturan ___ mejor que HOG.
3. **Balanceo:** entrenar con clases iguales (submuestreo) y ajustar el umbral en validación permite equilibrar precisión y sensibilidad. El costo es que la red no ve unas 27 000 imágenes sin grieta del entrenamiento. Para inspección se podría preferir un umbral con más sensibilidad.
4. **Por superficie:** ___.
5. **Grad-CAM:** en los aciertos el calor cae sobre ___. Los errores se deben a ___ (grietas muy finas, juntas, sombras, posibles errores de etiqueta).
6. **Trabajo futuro:** más épocas, otras arquitecturas (EfficientNet, MobileNet), entrenar con una superficie y evaluar con otra, o pasar a segmentación con datasets que tengan máscaras.

---

# 9. Referencias

- Maguire, M., Dorafshan, S. y Thomas, R. J. (2018). *SDNET2018: A concrete crack image dataset for machine learning applications*. Utah State University.
- He, K., Zhang, X., Ren, S. y Sun, J. (2016). *Deep Residual Learning for Image Recognition*.
- Kirillov, A. et al. (2023). *Segment Anything*.
- Yosinski, J. et al. (2014). *How transferable are features in deep neural networks?*
- Demšar, J. (2006). *Statistical comparisons of classifiers over multiple data sets*. JMLR 7.
- Nadeau, C. y Bengio, Y. (2003). *Inference for the generalization error*.
- Dietterich, T. (1998). *Approximate statistical tests for comparing supervised classification learning algorithms*.
- McNemar, Q. (1947). *Note on the sampling error of the difference between correlated proportions or percentages*.
- Efron, B. y Tibshirani, R. *An Introduction to the Bootstrap*.
- Montgomery, D. *Design and Analysis of Experiments*.
- Conover, W. J. e Iman, R. L. (1981). *Rank transformations as a bridge between parametric and nonparametric statistics*.
- Romano, J. et al. (2006). Uso del δ de Cliff como tamaño de efecto.
- Holm, S. (1979). *A simple sequentially rejective multiple test procedure*.
- Meinshausen, N. y Bühlmann, P. (2010). *Stability selection*.
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences*.
