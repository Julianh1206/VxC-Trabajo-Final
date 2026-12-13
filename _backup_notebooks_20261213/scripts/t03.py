NB = "03_redes_CNN.ipynb"
C = {}
C[1] = r"""# Redes neuronales convolucionales para detección de grietas (SDNET2018)

**Objetivo:** que la red aprenda las características directamente de las imágenes, en lugar de diseñarlas a mano (HOG), y compararla con la línea base clásica del notebook 02.

Se entrenan dos modelos:

| Modelo | Idea |
|---|---|
| **A. CNN propia** | Bloques `Conv2d → BatchNorm → ReLU → MaxPool`, entrenada desde cero |
| **B. Transfer learning (ResNet-18)** | Red preentrenada en ImageNet, reajustada (*fine-tuning*) para grietas |

Se usan las mismas particiones (`splits.csv`, por foto) y las mismas métricas que el notebook 02, con el umbral elegido en validación.

> En GPU (Colab) o en Apple Silicon (MPS) cada época tarda pocos minutos. En CPU puede tardar mucho: en ese caso usar `QUICK = True` para probar con una submuestra."""
C[2] = r"""## 0. (Solo Google Colab) Preparar los datos

Si se ejecuta en Colab, subir a una carpeta de Drive:
- `SDNET2018.zip`
- `splits.csv`
- `clasico_test.csv` y `clasico_test_balanceado.csv` (opcionales, de `resultados/`, para comparar con el notebook 02)

Activar la GPU en **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU (T4)**.

La siguiente celda monta Drive, copia el zip al disco local de Colab y lo descomprime, porque leer 56 000 imágenes desde Drive es muy lento. En un computador local esta celda no hace nada."""
C[8] = r"""### 2.1 Dataset, normalización y *data augmentation*

- Las imágenes se leen del disco por lotes y se convierten a tensores `canales × alto × ancho`.
- Se normalizan con la media y desviación de ImageNet, que es lo que espera ResNet.
- **Data augmentation** (solo en *train*): volteos, rotaciones de 90° y pequeños cambios de brillo y contraste. Una grieta sigue siendo grieta si se voltea o rota."""
C[10] = r"""### 2.2 Balanceo de clases

Se entrena con el mismo conjunto balanceado que los modelos clásicos del notebook 02 (`train_balanceado`): todas las grietas de *train* y la misma cantidad de imágenes sin grieta, elegidas al azar en cada superficie. Así las clases quedan 50/50 y todos los modelos ven las mismas imágenes.

- Como las clases están balanceadas, la pérdida es `CrossEntropyLoss` sin pesos.
- Validación y test conservan la proporción real (~15 % de grietas). Como la red entrena con 50/50, sus probabilidades quedan infladas para la clase grieta, y por eso el umbral se ajusta en validación."""
C[12] = r"""## 3. Funciones de entrenamiento y evaluación

Ciclo estándar (`zero_grad → forward → loss → backward → step`) con tres agregados:
1. Al final de cada época se calculan en validación el F1 y el AP.
2. Se guardan los pesos de la mejor época según el AP en validación (*early stopping*).
3. Un *scheduler* baja la tasa de aprendizaje poco a poco (*cosine annealing*)."""
C[14] = r"""## 4. Modelo A: CNN propia

Cambios frente a una CNN pequeña, porque aquí las imágenes son de 224×224:

- **Más bloques** (`channels=(32, 64, 128, 256)`): cada `MaxPool` reduce el tamaño a la mitad y el campo receptivo alcanza a cubrir grietas largas.
- **`BatchNorm2d`** después de cada convolución: estabiliza y acelera el entrenamiento.
- **`AdaptiveAvgPool2d(1)`** en lugar de `Flatten`: la capa lineal queda pequeña (256 → 2) y no importa dónde está la grieta en el parche.
- `Dropout` antes de la capa final para reducir el sobreajuste."""
C[17] = r"""## 5. Modelo B: Transfer learning con ResNet-18

Una red entrenada con millones de imágenes de ImageNet ya aprendió filtros generales (bordes, texturas, formas). Se reutilizan esos filtros y se cambia solo la última capa (1000 clases → 2 clases). Luego se reajustan todos los pesos con una tasa de aprendizaje pequeña para no borrar lo aprendido.

ResNet-18 tiene ~11 M de parámetros. La primera ejecución descarga los pesos (~45 MB)."""
C[19] = r"""## 6. Evaluación final en TEST y comparación con el modelo clásico

Igual que en el notebook 02: el umbral se elige en validación y se aplica sin cambios a test."""
C[21] = r"""**Referencia: test balanceado (50/50).** Las mismas predicciones y umbrales evaluados sobre `test_balanceado`. La tabla principal es la anterior (proporción real)."""
C[25] = r"""## 7. ¿Qué mira la red? Mapas de características y Grad-CAM

**Mapas de características:** salidas de los filtros de la primera capa de la CNN propia.

**Grad-CAM:** usa los gradientes de la última capa convolucional para mostrar qué zonas hicieron subir el puntaje de "grieta". Si el modelo aprendió bien, el calor cae sobre la grieta y no sobre sombras o bordes."""
C[29] = r"""## 8. Conclusiones

> Completar con los números de la ejecución.

1. **CNN propia vs. ResNet-18:** la CNN propia (~1,2 M parámetros) alcanzó F1 = ___, y ResNet-18 con *fine-tuning* F1 = ___. El transfer learning ___ porque ___.
2. **Clásico vs. redes:** frente al mejor modelo con HOG (F1 = ___), la mejor red mejora ___ puntos de F1 y ___ de AP.
3. **Balanceo:** entrenar 50/50 y ajustar el umbral en validación equilibra precisión y recall. El costo es que la red no ve ~27 000 imágenes sin grieta de *train*.
4. **Por superficie:** ___.
5. **Grad-CAM:** en los aciertos el calor cae sobre ___. Los errores se deben a ___ (grietas muy finas, juntas, sombras, posibles errores de etiqueta).
6. **Trabajo futuro:** más épocas, otras arquitecturas (EfficientNet, MobileNet), entrenar con una superficie y evaluar con otra, o pasar a segmentación con datasets que tengan máscaras."""
REFS = r"""## Referencias

- Material del curso Visión por Computador 2026-2S: clases 4 y 5 y taller de CNN.
- He, K., Zhang, X., Ren, S. y Sun, J. (2016). Deep Residual Learning for Image Recognition.
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization."""
