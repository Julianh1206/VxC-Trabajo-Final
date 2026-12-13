NB = "006_sam_resnet.ipynb"
C = {}
C[0] = r"""# 006 · Redes preentrenadas: ResNet y SAM frente a la caracterización clásica

Visión por Computador 2026-2S. Trabajo final, propuesta 3: grietas en concreto.

Los notebooks 001 a 005 construyeron una ruta clásica (preprocesamiento, 72 características y clasificadores) y una CNN propia entrenada desde cero, con el mismo protocolo: partición por foto (183 fotos de entrenamiento, 47 de prueba), validación cruzada de 5 pliegues por foto, balanceo por superficie e IC remuestreando fotos.

Aquí se agregan dos redes preentrenadas para ver si mejoran lo obtenido y qué ven que no vean las 72 características:

- **ResNet-18**, preentrenada en ImageNet, de dos formas: como extractor congelado (512 activaciones más un clasificador lineal) y con ajuste fino sobre la misma imagen de 96 px que usó la CNN propia.
- **SAM** (Segment Anything Model), de dos formas: su codificador de imagen como extractor de características, y su decodificador de máscaras guiado por los puntos de mayor respuesta del realce lineal del 002, para segmentar la grieta y medir sobre ella las mismas características de forma del 003.

Se usan los mismos recortes, partición, pliegues, balanceo y pruebas estadísticas que en el 004 y el 005. La prueba retenida se usa una sola vez, en la sección 6.

**Mapa del notebook**

| # | Sección | Pregunta |
|---|---|---|
| 0 | Configuración, datos y protocolo | |
| 1 | Modelos de referencia (004/005) | ¿Contra qué se compara? |
| 2 | ResNet como extractor congelado + clasificador lineal | ¿Sirven las características de ImageNet? ¿Imagen original o preprocesada? |
| 3 | ResNet con ajuste fino | ¿Cuánto aporta el preentrenamiento? |
| 4 | SAM: embeddings y segmentación guiada | ¿La máscara de SAM es mejor que la del 002? |
| 5 | Redes vs las 72 características | ¿Qué propiedades codifican las redes? |
| 6 | Evaluación única en la prueba retenida | Tabla comparativa, pruebas pareadas, superficies, generalización cruzada |
| 7 | Costo computacional | |
| 8 | Conclusiones | |"""
C[1] = r"""### Antes de ejecutar

1. **Dependencias nuevas** (además de `requirements.txt`):

   ```
   pip install torchvision transformers
   ```

2. **Pesos preentrenados** (se descargan la primera vez y quedan en caché):
   - ResNet-18 ImageNet (`ResNet18_Weights.IMAGENET1K_V1`, 45 MB), caché en `~/.cache/torch/hub/checkpoints/`.
   - SAM ViT-B (`facebook/sam-vit-base`, 375 MB), caché en `~/.cache/huggingface/hub/`. Alternativa más liviana: `Zigeng/SlimSAM-uniform-50`.

3. **Requisitos previos:** haber ejecutado 002, 003, 004 y 005. Se leen `salidas/particion.csv`, `caracteristicas.csv.gz`, `seleccion_caracteristicas.json`, `modelado/modelos_finales.joblib`, `modelado/cnn_final.pt`, `modelado/cv_scores.csv`, `cache_cnn_96.npy` y `caracteristicas_analisis/resumen_variabilidad.csv`.

4. **Tiempo** (Mac con MPS, aproximado): embeddings de ResNet-18, 5 a 10 minutos por tipo de entrada; ajuste fino, 20 a 40 minutos; SAM es lo más lento, por eso se aplica a una submuestra estratificada (`N_SAM_ENT`, `N_SAM_PRU`) y la celda 4.1 estima el tiempo antes de lanzarlo. Los resultados intermedios se guardan en `salidas/redes_preentrenadas/` y se reutilizan (`RECALCULAR = False`)."""
C[5] = r"""### 0.1 Protocolo (el mismo del 004 y el 005)

- **Pliegues:** los 5 de `fold_cv`, por foto. Todo lo que aprende de los datos se ajusta dentro del pliegue de entrenamiento. El C del clasificador lineal se elige con la validación cruzada, nunca con la prueba.
- **Balanceo por superficie:** con `ESTRATEGIA_006 = 'pesos'` cada recorte pesa w = n_s / (2·n_clase,s) dentro de su superficie s. Las funciones son las mismas del 004.
- **Comparación en validación cruzada:** ANOVA con el pliegue como bloque, Friedman-Nemenyi y t corregida de Nadeau-Bengio.
- **Comparación en prueba:** IC 95 % por bootstrap de fotos (1 000 réplicas, los mismos remuestreos para todos los modelos) y McNemar con Holm.
- **SAM y la submuestra:** SAM se procesa sobre una submuestra estratificada. En prueba todos los modelos se comparan sobre los mismos recortes de esa submuestra."""
C[7] = r"""## 1. Modelos de referencia con sus números vigentes

Se recalculan las probabilidades en prueba de los modelos guardados por el 004, en vez de copiar las cifras del 005, por si el 004 se volvió a ejecutar (por ejemplo, la versión de 50 épocas). La celda avisa si difieren de `salidas/evaluacion/metricas_prueba_ic.csv`.

También se cargan las métricas por pliegue del 004 (`cv_scores.csv`) para comparar pliegue a pliegue.

> **Nota sobre `03_redes_CNN`** (ResNet-18, exactitud balanceada 0,862). Ese experimento usó una partición aleatoria por recorte, así que no es comparable con estas cifras. Aquí la ResNet se evalúa con partición por foto, y la diferencia entre ambas cifras es otra medida del efecto de la fuga."""
C[10] = r"""## 2. ResNet como extractor congelado

Cada recorte pasa por la ResNet hasta la penúltima capa y se obtiene un vector de 512 números. Encima se entrena solo una regresión logística con balanceo por superficie. Si un modelo lineal separa C de U con esos vectores, la información ya está en ellos.

Se prueban dos entradas:

| Entrada | Qué recibe la red | Por qué |
|---|---|---|
| `rgb` | el recorte original en color | es el tipo de imagen con el que se preentrenó la red |
| `prep` | la imagen gris normalizada del 002, repetida en 3 canales | la misma entrada de las características y de la CNN propia |

En ambos casos el recorte se lleva a 224 px y se normaliza con la media y desviación de ImageNet."""
C[12] = r"""### 2.1 Clasificador lineal sobre los embeddings y comparación con las 72 características

Todos con la misma regresión logística y el mismo balanceo, para que la diferencia venga solo de la representación:

- **R2:** las 72 características del 003.
- **ResNet `rgb`** y **ResNet `prep`:** los 512 embeddings.
- **R2 + ResNet:** las dos juntas. Si supera a ambas, las representaciones se complementan."""
C[15] = r"""### 2.2 ¿Las diferencias son reales? ANOVA con bloques, Friedman y t corregida

Diseño de un factor con el pliegue como bloque: `exactitud_bal ~ representación + pliegue`. Con 5 pliegues la potencia es baja, así que se acompaña con la t corregida de Nadeau-Bengio."""
C[17] = r"""## 3. ResNet con ajuste fino

Ahora se reentrena toda la ResNet desde los pesos de ImageNet. Todo lo demás es igual a la CNN propia del 004:

| Elemento | CNN propia (004) | ResNet ajustada (aquí) |
|---|---|---|
| Entrada | gris normalizada del 002, `tam_cnn` px (`cache_cnn_96.npy`) | la misma, en 3 canales y normalizada como ImageNet |
| Pesos iniciales | aleatorios | ImageNet |
| Pérdida | BCE ponderada con `pesos_por_superficie` | igual |
| Aumento de datos | rotaciones de 90° y reflexiones | igual |
| Parada temprana | AUC en el pliegue (k+1) mod 5 | igual |
| Muestras por época | `MUESTRAS_EPOCA` | `MUESTRAS_EPOCA_FT` |
| Optimizador | Adam, lr 1e-3 | AdamW, lr 1e-4 |

Cada pliegue da un puntaje comparable con la CNN propia y los clasificadores del 004."""
C[20] = r"""## 4. SAM: codificador de imagen y segmentación guiada de la grieta

SAM tiene un codificador de imagen (la parte costosa: produce un mapa de 256 × 64 × 64), un codificador de indicaciones (puntos o cajas) y un decodificador de máscaras. Se usan dos salidas:

1. **Embeddings:** del mapa se sacan tres resúmenes de 256 números (promedio global, máximo global y promedio dentro de la máscara de SAM), 768 en total.
2. **Segmentación guiada:** como SAM no sabe qué es una grieta, se le dan como puntos los `K_PUNTOS` máximos del realce lineal del 002 (separados al menos 24 px). De las 3 máscaras que devuelve se toma la de mayor `iou_scores`. Sobre ella se calculan las mismas 21 características de forma del 003, el contraste dentro/fuera, la respuesta lineal media y el Dice con la máscara del 002.

La pregunta: si SAM delimita mejor la grieta, sus descriptores de forma deberían separar mejor C de U."""
C[26] = r"""### 4.3 Cómo se ven las máscaras

Para cada superficie, dos recortes con grieta y dos sin grieta: imagen, puntos de la indicación, máscara del 002 (rojo) y máscara de SAM (verde)."""
C[28] = r"""### 4.4 ¿SAM y la máscara morfológica coinciden? ¿Qué máscara discrimina mejor?

1. **Coincidencia:** Dice entre ambas máscaras por superficie y clase, con ANOVA sobre rangos: `Dice ~ superficie * clase`.
2. **Discriminación:** δ de Cliff (C vs U) de cada característica de forma con la máscara del 002 (`forma_*`) y con la de SAM (`sam_forma_*`), sobre la misma submuestra. Wilcoxon pareado por característica para ver si |δ| es mayor con SAM."""
C[30] = r"""### 4.5 Clasificadores sobre la submuestra de SAM

Todos con la misma submuestra y los mismos pliegues:

| Modelo | Representación |
|---|---|
| LR · SAM embeddings | 768 dimensiones del codificador de SAM |
| RF · rasgos de la máscara SAM | ~30 características de la máscara de SAM |
| RF · R1 (submuestra) | las 10 características seleccionadas del 003 (referencia) |
| RF · R1 + rasgos SAM | ¿la máscara de SAM agrega algo? |
| LR · ResNet congelada (submuestra) | ResNet con la misma submuestra |"""
C[32] = r"""## 5. Las redes frente a las 72 características caracterizadas

Esta sección pregunta qué codifican las redes, con las mismas herramientas del 001 y el 003.

### 5.1 ¿Qué propiedades caracterizadas están contenidas en los embeddings?

Para cada una de las 72 características se ajusta una regresión ridge que la predice desde los embeddings, con validación cruzada por foto, y se reporta el R². Un R² alto indica que la red "sabe" esa propiedad. Antes, las características se pasan a puntajes normales por rangos.

Luego se cruza ese R² con el δ de Cliff y el η² de superficie del 003 (`resumen_variabilidad.csv`): ¿la red codifica mejor las características que separan grietas o las que describen el tipo de concreto?"""
C[35] = r"""### 5.2 ¿Cuánto de los embeddings explican las 72 características? (la dirección inversa)

Los embeddings se resumen con sus 20 primeras componentes principales y se predicen desde las 72 características. La varianza explicada indica qué parte de lo que ve la red ya estaba medido por la caracterización clásica."""
C[37] = r"""### 5.3 Variabilidad de las representaciones aprendidas, con las herramientas del 003

Se aplica a las 10 primeras componentes principales de cada embedding el mismo análisis del 003 (η² de clase contra η² de superficie, e ICC por foto) y se dibujan en el mismo plano que las 72 características. Si quedan abajo a la derecha, la red describe sobre todo la superficie, lo que anticipa problemas al cambiar de superficie (sección 6.5)."""
C[39] = r"""## 6. Evaluación única en la prueba retenida

### 6.0 Modelos finales

Se reentrenan con todo el entrenamiento (o toda la submuestra, para SAM) con los hiperparámetros elegidos. La ResNet ajustada final usa 4 pliegues para entrenar y el pliegue 0 para la parada temprana, igual que la CNN del 004.

Además se define, antes de mirar la prueba, una votación suave: el promedio de las probabilidades del mejor clásico, la CNN propia y la ResNet ajustada. Su umbral es el promedio de los tres umbrales."""
C[41] = r"""### 6.1 Cuadro comparativo con IC 95 % por bootstrap de fotos

Igual que en el 005: se remuestrean las fotos de prueba (1 000 réplicas) y se recalculan las métricas, con los mismos remuestreos para todos los modelos. Primero la tabla sobre toda la prueba y después sobre la submuestra de SAM."""
C[45] = r"""### 6.2 ¿Las diferencias son reales? Bootstrap pareado por fotos y McNemar

Cada modelo nuevo se compara con cada referencia (mejor clásico, Random Forest, CNN propia y votación suave): diferencia de exactitud balanceada, F1 de C y AUC con IC 95 %, p bootstrap y McNemar. Los p se ajustan por Holm. El bootstrap por fotos es la prueba principal; McNemar es más optimista porque trata los recortes como independientes."""
C[47] = r"""### 6.3 Matrices de confusión, global y por superficie

Para el mejor modelo nuevo sobre toda la prueba y para el mejor de la submuestra SAM, en conteos y normalizadas por fila."""
C[49] = r"""### 6.3 bis Comparación visual de los modelos

No ejecuta modelos: usa las probabilidades ya calculadas (`PROB`) sobre la submuestra SAM de prueba.

- **Izquierda:** un recorte por superficie y clase (el de mayor desacuerdo entre modelos), con la probabilidad de grieta de cada modelo. Una X marca un error.
- **Derecha:** exactitud balanceada de cada modelo, global y por superficie."""
C[51] = r"""### 6.4 Desempeño por superficie: ¿la ventaja de la red depende de la superficie?

1. Métricas por superficie con IC por fotos.
2. Regresión logística del acierto con `modelo × superficie × clase`, errores agrupados por foto y pruebas de Wald. La interacción `modelo:superficie` dice si la diferencia entre la red y el mejor clásico cambia según la superficie."""
C[53] = r"""### 6.5 Tabla de generalización cruzada entre superficies

El clasificador lineal sobre la ResNet congelada se entrena con una sola superficie (filas) y se evalúa en cada superficie (columnas). Se compara con la misma tabla del mejor clásico (modelos `solo D/P/W` del 004). La caída por transferencia se estima con IC por bootstrap de fotos. Si la red cae menos, es más robusta al cambio de concreto."""
C[55] = r"""### 6.6 Validación cruzada vs prueba

Si la exactitud balanceada en prueba cae dentro del rango de la validación cruzada, el protocolo estimó bien el desempeño."""
C[57] = r"""## 7. Costo computacional

Tiempo por recorte y número de parámetros. Para los modelos sobre embeddings, el costo es el de la red más el del clasificador; para los clásicos no se incluye la extracción de características."""
C[59] = r"""## 8. Tabla resumen y conclusiones

Para cada modelo: exactitud balanceada en validación cruzada y en prueba con IC, F1 de C, AUC, AP y diferencia con la votación suave del 005."""
C[61] = r"""> Completar con los números de la ejecución. Guía:

1. **Extractor congelado (sección 2).** Regresión logística sobre ResNet frente a la misma sobre las 72 características. ¿Qué entrada funcionó mejor, color o preprocesada? ¿R2 + ResNet supera a ambos?
2. **Ajuste fino (sección 3).** ResNet ajustada frente a la CNN propia, pliegue a pliegue. ¿Converge en menos épocas?
3. **SAM (sección 4).** ¿Su máscara coincide con la del 002? ¿Sus descriptores de forma separan mejor? ¿Agregan algo a R1? SAM se entrenó para segmentar objetos, y una grieta fina sobre textura rugosa es casi lo contrario.
4. **Qué codifican las redes (sección 5).** Qué familias se predicen desde los embeddings y si la red codifica mejor las que separan grietas o las que describen la superficie. Qué parte de los embeddings explican las 72 características.
5. **Prueba retenida (sección 6).** Cuadro con IC y si cada diferencia excluye el 0. Si el IC incluye 0, con 47 fotos de prueba los modelos son equivalentes.
6. **Superficies y generalización (6.4 y 6.5).** Si la ventaja de la red depende de la superficie y si pierde menos al cambiar de concreto.
7. **Costo (sección 7).** Parámetros y milisegundos por recorte frente a un Random Forest sobre 10 características.
8. **Relación con `03_redes_CNN`.** La cifra de 0,862 usó partición por recorte; compararla con la ResNet de aquí (partición por foto) y con la inflación por fuga medida en el 004."""
REFS = r"""## Referencias

- Material del curso Visión por Computador 2026-2S: clases 3, 4, 5 y 6, rúbrica del trabajo final y propuesta 3.
- He, K., Zhang, X., Ren, S. y Sun, J. (2016). Deep Residual Learning for Image Recognition.
- Kirillov, A. et al. (2023). Segment Anything.
- Yosinski, J. et al. (2014). How transferable are features in deep neural networks?
- Nadeau, C. y Bengio, Y. (2003). Inference for the generalization error.
- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets.
- Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms."""
