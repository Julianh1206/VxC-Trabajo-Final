"""Cadena de preprocesamiento para SDNET2018 (notebook 002).

Etapas (Clase 1 y Clase 2):
    1. Lectura en escala de grises (notebook 001, sección 5: el color no separa C de U).
    2. Normalización de contraste: ninguna / expansión por percentiles / ecualización global / CLAHE.
    3. Suavizado previo al gradiente: ninguno / gaussiano(σ) / mediana / bilateral.
    4. Realce de la grieta (la grieta es OSCURA, DELGADA y ALARGADA):
         'fondo'            : fondo estimado con mediana 31x31 − imagen (corrección de sombreado, Clase 1 diap. 154)
         'blackhat'         : cierre con disco − imagen (estructuras oscuras más angostas que el disco)
         'blackhat_lineal'  : máximo, sobre n orientaciones, de la APERTURA con un segmento de longitud L
                              aplicada al black-hat. La apertura lineal conserva solo lo que contiene un
                              segmento de L píxeles en alguna orientación (grietas) y borra los puntos
                              oscuros aislados de la rugosidad y los poros (propuesta 3).
    5. Máscara binaria: umbral sobre la respuesta + eliminación de componentes pequeñas.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

PARAMS_DEFECTO = {
    "normalizacion": "clahe",   # 'ninguna' | 'percentiles' | 'ecualizacion' | 'clahe'
    "clahe_clip": 2.0,
    "clahe_tile": 8,
    "suavizado": "gauss",       # 'ninguno' | 'gauss' | 'mediana' | 'bilateral'
    "sigma": 1.0,
    "realce": "blackhat_lineal",  # 'fondo' | 'blackhat' | 'blackhat_lineal'
    "disco": 15,                # diámetro del disco del black-hat (> ancho de grieta en píxeles)
    "long_linea": 15,           # longitud L del segmento (px)
    "n_orient": 8,              # orientaciones: 0°, 22,5°, ..., 157,5°
    "umbral_respuesta": 12.0,   # niveles de gris; se recalibra en el notebook 002
    "area_min": 30,             # px; componentes más pequeñas se descartan
}


def cargar_parametros(ruta="salidas/parametros_preprocesamiento.json"):
    """Parámetros elegidos en el notebook 002 (si existen) sobre los valores por defecto."""
    p = dict(PARAMS_DEFECTO)
    if Path(ruta).exists():
        p.update(json.loads(Path(ruta).read_text()))
    return p


def leer_gris(ruta):
    g = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise IOError(f"No se pudo leer {ruta}")
    return g


# ------------------------------------------------------------------------------------------------
def normalizar(g, metodo="clahe", clip=2.0, tile=8):
    if metodo == "ninguna":
        return g
    if metodo == "percentiles":   # expansión lineal del histograma p1–p99 (Clase 1 diap. 104–106)
        p1, p99 = np.percentile(g, (1, 99))
        if p99 <= p1:
            return g
        return np.clip((g.astype(np.float32) - p1) * 255.0 / (p99 - p1), 0, 255).astype(np.uint8)
    if metodo == "ecualizacion":  # ecualización global (Clase 1 diap. 107–111)
        return cv2.equalizeHist(g)
    if metodo == "clahe":         # ecualización adaptativa con límite de contraste
        return _clahe(float(clip), int(tile)).apply(g)
    raise ValueError(metodo)


@lru_cache(maxsize=16)
def _clahe(clip, tile):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))


def suavizar(g, metodo="gauss", sigma=1.0):
    if metodo == "ninguno" or (metodo == "gauss" and sigma <= 0):
        return g
    if metodo == "gauss":
        return cv2.GaussianBlur(g, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    if metodo == "mediana":
        return cv2.medianBlur(g, 3)
    if metodo == "bilateral":
        return cv2.bilateralFilter(g, 7, 30, 5)
    raise ValueError(metodo)


# ------------------------------------------------------------------------------------------------
@lru_cache(maxsize=16)
def kernels_lineales(L=15, n=8):
    """Elementos estructurantes en forma de segmento de L píxeles en n orientaciones."""
    ks = []
    c = L // 2
    for ang in np.arange(n) * 180.0 / n:
        k = np.zeros((L, L), np.uint8)
        dx, dy = np.cos(np.deg2rad(ang)) * c, np.sin(np.deg2rad(ang)) * c
        cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
        ks.append(k)
    return tuple(ks)


@lru_cache(maxsize=8)
def _disco(d):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


def realzar(g, metodo="blackhat_lineal", disco=15, L=15, n=8, devolver_orientaciones=False):
    """Mapa de respuesta float32 donde la grieta queda BRILLANTE y el fondo cerca de 0."""
    if metodo == "fondo":
        fondo = cv2.medianBlur(g, 31)
        return cv2.subtract(fondo, g).astype(np.float32)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, _disco(disco), borderType=cv2.BORDER_REFLECT)
    if metodo == "blackhat":
        return bh.astype(np.float32)
    if metodo == "blackhat_lineal":
        ops = np.stack([cv2.morphologyEx(bh, cv2.MORPH_OPEN, k, borderType=cv2.BORDER_REFLECT)
                        for k in kernels_lineales(L, n)])
        r = ops.max(axis=0).astype(np.float32)
        return (r, ops) if devolver_orientaciones else r
    raise ValueError(metodo)


def mascara(resp, umbral=12.0, area_min=30):
    """Umbral fijo sobre la respuesta + apertura 3x3 + eliminación de componentes con área < area_min."""
    m = (resp > umbral).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= area_min
    return (keep[lab] * 255).astype(np.uint8)


def preprocesar(g, p=None):
    """Aplica toda la cadena. Devuelve dict con 'gris', 'norm' (normalizada y suavizada), 'realce', 'mascara'."""
    p = p or PARAMS_DEFECTO
    n = normalizar(g, p["normalizacion"], p["clahe_clip"], p["clahe_tile"])
    s = suavizar(n, p["suavizado"], p["sigma"])
    r = realzar(s, p["realce"], p["disco"], p["long_linea"], p["n_orient"])
    return {"gris": g, "norm": s, "realce": r, "mascara": mascara(r, p["umbral_respuesta"], p["area_min"])}


# ------------------------------------------------------------------------------------------------
def puntaje_respuesta(resp, q=99.5):
    """Resumen de la respuesta de una imagen en un solo número: percentil q (las grietas ocupan <2 % del recorte)."""
    return float(np.percentile(resp, q))


def puntajes_configuraciones(ruta, configuraciones):
    """Para el experimento del notebook 002: puntaje de una imagen bajo varias configuraciones.
    configuraciones: lista de dicts con claves normalizacion, clahe_clip, clahe_tile, suavizado, sigma, realce."""
    g = leer_gris(ruta)
    cache_n, out = {}, []
    for c in configuraciones:
        kn = (c["normalizacion"], c.get("clahe_clip", 2.0), c.get("clahe_tile", 8))
        if kn not in cache_n:
            cache_n[kn] = normalizar(g, *kn)
        s = suavizar(cache_n[kn], c["suavizado"], c.get("sigma", 1.0))
        r = realzar(s, c["realce"], c.get("disco", 15), c.get("long_linea", 15), c.get("n_orient", 8))
        out.append(puntaje_respuesta(r))
    return out


def estadisticos_globales(ruta, p=None):
    """Brillo, contraste y rango p5–p95 de la imagen original y de la normalizada (para medir variabilidad)."""
    g = leer_gris(ruta)
    p = p or PARAMS_DEFECTO
    n = suavizar(normalizar(g, p["normalizacion"], p["clahe_clip"], p["clahe_tile"]), p["suavizado"], p["sigma"])
    res = {}
    for nombre, im in (("orig", g), ("prep", n)):
        p5, p95 = np.percentile(im, (5, 95))
        res |= {f"media_{nombre}": float(im.mean()), f"desv_{nombre}": float(im.std()), f"rango_{nombre}": float(p95 - p5)}
    return res


def longitud_componente_mayor(mask):
    """Lado mayor de la caja envolvente de la componente conexa más grande (0 si la máscara está vacía)."""
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return 0.0
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return float(max(st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]))


def puntajes_umbral(ruta, p, umbrales):
    """Para elegir el umbral de la máscara: longitud de la componente mayor y fracción de píxeles sobre
    cada umbral, calculando la respuesta una sola vez."""
    g = leer_gris(ruta)
    s = suavizar(normalizar(g, p["normalizacion"], p["clahe_clip"], p["clahe_tile"]), p["suavizado"], p["sigma"])
    r = realzar(s, p["realce"], p["disco"], p["long_linea"], p["n_orient"])
    out = []
    for t in umbrales:
        out.append((longitud_componente_mayor(mascara(r, t, p["area_min"])), float((r > t).mean())))
    return out
