"""Extracción de características por recorte (notebook 003).

Familias (Clase 3, Clase 2 y propuesta 3):
    po_    estadísticos de primer orden del histograma (Clase 3 diap. 45–46)
    glcm_  textura por matriz de co-ocurrencia de niveles de gris (Haralick), media y rango sobre 4 ángulos
    bor_   bordes y gradiente: Sobel, Prewitt, Canny, coherencia del tensor de estructura (Clase 2 diap. 40–63)
    lin_   respuesta del realce morfológico lineal (notebook 002)
    forma_ descriptores de forma y región de la máscara y de su componente mayor (Clase 3 diap. 19–39)
    HOG    histograma de gradientes orientados (Taller S3, scikit-image), como representación aparte
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import stats
from skimage.feature import graycomatrix, graycoprops, hog
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

from . import preprocesamiento as pre

ANGULOS = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
DISTANCIAS = [1, 3, 5]
PROPS_GLCM = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
NIVELES_GLCM = 32
TAM_HOG = 64


# ------------------------------------------------------------------------------------------------
def primer_orden(g):
    """Media, desviación, asimetría, curtosis, entropía, uniformidad (energía), percentiles."""
    x = g.ravel().astype(np.float64)
    h = np.bincount(g.ravel(), minlength=256) / x.size
    hnz = h[h > 0]
    p5, p50, p95 = np.percentile(x, (5, 50, 95))
    return {"po_media": x.mean(), "po_desv": x.std(), "po_asimetria": float(stats.skew(x)),
            "po_curtosis": float(stats.kurtosis(x)), "po_entropia": float(-(hnz * np.log2(hnz)).sum()),
            "po_uniformidad": float((h ** 2).sum()), "po_p5": p5, "po_mediana": p50, "po_p95": p95,
            "po_rango_p5_p95": p95 - p5}


def textura_glcm(gn):
    """GLCM simétrica y normalizada con 32 niveles, distancias 1, 3, 5 px y 4 ángulos.
    Para cada propiedad y distancia: media sobre ángulos (textura) y rango sobre ángulos (anisotropía:
    una grieta orientada hace que la textura dependa de la dirección)."""
    q = (gn.astype(np.uint16) * NIVELES_GLCM // 256).astype(np.uint8)
    M = graycomatrix(q, DISTANCIAS, ANGULOS, levels=NIVELES_GLCM, symmetric=True, normed=True)
    out = {}
    for prop in PROPS_GLCM:
        v = graycoprops(M, prop)                      # (distancias, ángulos)
        for i, d in enumerate(DISTANCIAS):
            out[f"glcm_{prop}_d{d}_media"] = float(v[i].mean())
            out[f"glcm_{prop}_d{d}_rango"] = float(v[i].max() - v[i].min())
    return out


def bordes(gn):
    """Gradiente (Sobel, Prewitt), Canny y orientación dominante (tensor de estructura)."""
    f = gn.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT)
    mag = np.hypot(gx, gy)
    kx = np.array([[-1, 0, 1]] * 3, np.float32)
    px = cv2.filter2D(f, cv2.CV_32F, kx, borderType=cv2.BORDER_REFLECT)
    py = cv2.filter2D(f, cv2.CV_32F, kx.T, borderType=cv2.BORDER_REFLECT)
    canny = cv2.Canny(gn, 40, 100, L2gradient=True)
    # Tensor de estructura global sobre el 5 % de píxeles con mayor gradiente
    t = np.percentile(mag, 95)
    sel = mag >= t
    jxx, jyy, jxy = (gx[sel] ** 2).sum(), (gy[sel] ** 2).sum(), (gx[sel] * gy[sel]).sum()
    tr = jxx + jyy
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / tr if tr > 0 else 0.0
    # Dispersión circular de la orientación (ángulo doble, ponderada por magnitud)
    th = np.arctan2(gy[sel], gx[sel]) * 2
    w = mag[sel]
    R = np.hypot((w * np.cos(th)).sum(), (w * np.sin(th)).sum()) / max(w.sum(), 1e-9)
    return {"bor_sobel_media": float(mag.mean()), "bor_sobel_p99": float(np.percentile(mag, 99)),
            "bor_prewitt_media": float(np.hypot(px, py).mean()),
            "bor_canny_densidad": float((canny > 0).mean()),
            "bor_coherencia": float(coh), "bor_dispersion_orient": float(1 - R)}


def respuesta_lineal(resp, ops, umbral):
    """Resumen del mapa de realce y de su anisotropía entre orientaciones."""
    por_orient = ops.reshape(ops.shape[0], -1).astype(np.float32).sum(axis=1)
    return {"lin_p995": float(np.percentile(resp, 99.5)), "lin_p99": float(np.percentile(resp, 99)),
            "lin_media": float(resp.mean()), "lin_frac_sobre_T": float((resp > umbral).mean()),
            "lin_anisotropia": float((por_orient.max() - por_orient.min()) / max(por_orient.max() + por_orient.min(), 1e-9))}


def forma(mask):
    """Descriptores de forma y región (Clase 3) sobre la máscara binaria y su componente mayor."""
    m = mask > 0
    lab = label(m, connectivity=2)
    regiones = regionprops(lab)
    base = {"forma_n_componentes": len(regiones), "forma_frac_area": float(m.mean()),
            "forma_euler": int(regionprops(m.astype(np.uint8))[0].euler_number) if m.any() else 0}
    vacio = {k: 0.0 for k in ["forma_area_mayor", "forma_perimetro_mayor", "forma_eje_mayor", "forma_eje_menor",
                              "forma_excentricidad", "forma_solidez", "forma_extension", "forma_feret",
                              "forma_circularidad", "forma_aspecto_caja", "forma_long_esqueleto", "forma_tortuosidad",
                              "forma_rectitud", "forma_alineacion_ejes", "forma_bordes_tocados", "forma_hu1", "forma_hu2",
                              "forma_long_esqueleto_total"]}
    if not regiones:
        return base | vacio
    r = max(regiones, key=lambda x: x.area)
    minr, minc, maxr, maxc = r.bbox
    h, w = maxr - minr, maxc - minc
    comp = lab == r.label
    esq = skeletonize(comp)
    long_esq = float(esq.sum())
    feret = float(r.feret_diameter_max) if r.area > 1 else 1.0
    ys, xs = np.nonzero(comp)
    if len(xs) > 2:
        ev, evec = np.linalg.eigh(np.cov(np.vstack([xs, ys])))
        rect = 1 - np.sqrt(max(ev[0], 0) / max(ev[1], 1e-9))
        ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1])) % 180
        alin = float(np.cos(np.deg2rad(4 * ang)))
    else:
        rect, alin = 0.0, 0.0
    H, W = mask.shape
    bordes_t = int(minr == 0) + int(minc == 0) + int(maxr == H) + int(maxc == W)
    hu = cv2.HuMoments(cv2.moments(comp.astype(np.uint8))).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    per = float(r.perimeter) if r.perimeter > 0 else 1.0
    return base | {
        "forma_area_mayor": float(r.area), "forma_perimetro_mayor": per,
        "forma_eje_mayor": float(r.axis_major_length), "forma_eje_menor": float(r.axis_minor_length),
        "forma_excentricidad": float(r.eccentricity), "forma_solidez": float(r.solidity),
        "forma_extension": float(r.extent), "forma_feret": feret,
        "forma_circularidad": float(4 * np.pi * r.area / per ** 2),
        "forma_aspecto_caja": float(max(h, w) / max(min(h, w), 1)),
        "forma_long_esqueleto": long_esq, "forma_tortuosidad": float(long_esq / max(feret, 1.0)),
        "forma_rectitud": float(rect), "forma_alineacion_ejes": alin, "forma_bordes_tocados": bordes_t,
        "forma_hu1": float(hu[0]), "forma_hu2": float(hu[1]),
        "forma_long_esqueleto_total": float(skeletonize(m).sum()),
    }


def descriptor_hog(gn):
    """HOG de la imagen normalizada reducida a 64x64: 9 orientaciones, celdas 16x16, bloques 2x2 → 324 valores."""
    g = cv2.resize(gn, (TAM_HOG, TAM_HOG), interpolation=cv2.INTER_AREA)
    return hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys",
               feature_vector=True).astype(np.float32)


def extraer(ruta, p):
    """Todas las características de un recorte. Devuelve (dict de características escalares, vector HOG)."""
    g = pre.leer_gris(ruta)
    gn = pre.suavizar(pre.normalizar(g, p["normalizacion"], p["clahe_clip"], p["clahe_tile"]), p["suavizado"], p["sigma"])
    resp, ops = pre.realzar(gn, "blackhat_lineal", p["disco"], p["long_linea"], p["n_orient"], devolver_orientaciones=True)
    if p["realce"] != "blackhat_lineal":
        resp = pre.realzar(gn, p["realce"], p["disco"], p["long_linea"], p["n_orient"])
    mask = pre.mascara(resp, p["umbral_respuesta"], p["area_min"])
    f = {}
    f |= primer_orden(g)
    f |= textura_glcm(gn)
    f |= bordes(gn)
    f |= respuesta_lineal(resp, ops, p["umbral_respuesta"])
    f |= forma(mask)
    return f, descriptor_hog(gn)


def extraer_lote(rutas, p):
    """Para paralelizar por lotes (menos sobrecarga que una tarea por imagen)."""
    fs, hs = [], []
    for r in rutas:
        f, h = extraer(r, p)
        fs.append(f); hs.append(h)
    return fs, np.stack(hs)
