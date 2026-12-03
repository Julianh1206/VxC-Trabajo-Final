# VxC-Trabajo-Final
Trabajo final del curso de VxC - Semestre 2026-II

## Proyecto

Clasificación de parches 256×256 de concreto (tableros de puente, muros y pavimentos) en **con grieta / sin grieta** usando [SDNET2018](https://digitalcommons.usu.edu/all_datasets/48/).

## Estructura

```
dataset/                       # SDNET2018 descomprimido (no versionado): D/, P/, W/ con subcarpetas C* y U*
eda/
  01_analisis_exploratorio.ipynb   # análisis exploratorio inicial y propuestas de metodología
  sdnet_features.py                # extracción de características por imagen (genera eda/outputs/features.csv)
```

## Cómo ejecutar

1. Descargar SDNET2018 y descomprimirlo en `dataset/` (debe quedar `dataset/D/CD`, `dataset/D/UD`, etc.).
2. Instalar dependencias: `pip install -r requirements.txt`.
3. Abrir `eda/01_analisis_exploratorio.ipynb` y ejecutarlo. La primera vez calcula las características (~3 min).
