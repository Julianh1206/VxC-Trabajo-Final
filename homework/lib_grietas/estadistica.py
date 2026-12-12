"""Herramientas estadísticas para analizar la variabilidad de los datos y de los resultados.

Todas las funciones devuelven DataFrames o tuplas simples para que se puedan tabular en el informe.
Convenciones:
    * Intervalos de confianza (IC) al 95 % salvo que se indique otra cosa.
    * Los bootstrap usan un generador con semilla fija para que los resultados sean reproducibles.
    * "Cluster bootstrap": se remuestrean FOTOS ORIGINALES (id_foto), no recortes, porque los recortes
      de una misma foto no son independientes (comparten cámara, iluminación y textura).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

SEED = 42


# ----------------------------------------------------------------------------------------------
# Intervalos de confianza
# ----------------------------------------------------------------------------------------------
def ic_bootstrap(x, estadistico=np.mean, n_boot=2000, alpha=0.05, seed=SEED):
    """IC percentil por bootstrap de un estadístico de una muestra. Devuelve (estimado, li, ls)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = np.apply_along_axis(estadistico, 1, x[idx]) if estadistico not in (np.mean, np.median, np.std) \
        else estadistico(x[idx], axis=1)
    return float(estadistico(x)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def ic_wilson(k, n, alpha=0.05):
    """IC de Wilson para una proporción k/n (mejor que el de Wald cuando p es pequeña)."""
    if n == 0:
        return np.nan, np.nan, np.nan
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    centro = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    medio = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return p, centro - medio, centro + medio


def resumen_con_ic(df, variables, por, n_boot=2000):
    """Tabla media [IC95 %], mediana [IC95 %], desviación estándar [IC95 %] por grupo."""
    filas = []
    for clave, sub in df.groupby(por, observed=True):
        clave = clave if isinstance(clave, tuple) else (clave,)
        for v in variables:
            m, ml, mu = ic_bootstrap(sub[v], np.mean, n_boot)
            md, mdl, mdu = ic_bootstrap(sub[v], np.median, n_boot)
            s, sl, su = ic_bootstrap(sub[v], np.std, n_boot)
            filas.append({**dict(zip(por if isinstance(por, list) else [por], clave)), "variable": v,
                          "n": int(sub[v].notna().sum()),
                          "media": m, "media_IC": f"[{ml:.3g}, {mu:.3g}]",
                          "mediana": md, "mediana_IC": f"[{mdl:.3g}, {mdu:.3g}]",
                          "desv": s, "desv_IC": f"[{sl:.3g}, {su:.3g}]",
                          "CV_%": 100 * s / m if m != 0 else np.nan})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------------------------
# Tamaños de efecto
# ----------------------------------------------------------------------------------------------
def cliff_delta(x, y):
    """Delta de Cliff: P(X > Y) − P(X < Y). |δ| < 0.147 despreciable, < 0.33 pequeño, < 0.474 mediano, ≥ grande
    (Romano et al., 2006). Se calcula con la U de Mann-Whitney: δ = 2·U/(n1·n2) − 1."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return 2 * u / (len(x) * len(y)) - 1


def magnitud_cliff(d):
    d = abs(d)
    return "despreciable" if d < 0.147 else "pequeño" if d < 0.33 else "mediano" if d < 0.474 else "grande"


def hedges_g(x, y):
    """g de Hedges (d de Cohen con corrección por muestra pequeña)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n1, n2 = len(x), len(y)
    sp = np.sqrt(((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (n1 + n2 - 2))
    d = (x.mean() - y.mean()) / sp if sp > 0 else 0.0
    return d * (1 - 3 / (4 * (n1 + n2) - 9))


def cramer_v(tabla):
    """V de Cramér para una tabla de contingencia (asociación entre dos variables categóricas)."""
    tabla = np.asarray(tabla)
    chi2 = stats.chi2_contingency(tabla, correction=False)[0]
    n = tabla.sum()
    return np.sqrt(chi2 / (n * (min(tabla.shape) - 1)))


# ----------------------------------------------------------------------------------------------
# Supuestos del ANOVA
# ----------------------------------------------------------------------------------------------
def pruebas_supuestos(df, variable, grupos):
    """Normalidad por grupo (Shapiro-Wilk y D'Agostino-Pearson) y homogeneidad de varianzas entre grupos
    (Levene clásico con la media y Brown-Forsythe con la mediana, que es robusto a la no normalidad)."""
    muestras = [g[variable].dropna().values for _, g in df.groupby(grupos, observed=True)]
    shapiro_p = [stats.shapiro(m[:5000]).pvalue for m in muestras]
    dagostino_p = [stats.normaltest(m).pvalue for m in muestras]
    return {
        "variable": variable,
        "grupos": len(muestras),
        "Shapiro p mín": float(np.min(shapiro_p)),
        "grupos no normales (Shapiro p<0,05)": int(np.sum(np.array(shapiro_p) < 0.05)),
        "D'Agostino p mín": float(np.min(dagostino_p)),
        "Levene p": float(stats.levene(*muestras, center="mean").pvalue),
        "Brown-Forsythe p": float(stats.levene(*muestras, center="median").pvalue),
        "razón varianzas máx/mín": float(max(np.var(m, ddof=1) for m in muestras) /
                                         max(min(np.var(m, ddof=1) for m in muestras), 1e-12)),
    }


# ----------------------------------------------------------------------------------------------
# ANOVA
# ----------------------------------------------------------------------------------------------
def anova_factorial(df, variable, factores, tipo=2, robusto=None, rangos=False):
    """ANOVA factorial (con interacciones) de `variable` frente a `factores` (lista de columnas categóricas).

    tipo     : suma de cuadrados tipo 2 (adecuada si la interacción no domina) o 3.
    robusto  : None o 'hc3' (errores estándar robustos a heterocedasticidad, White/MacKinnon).
    rangos   : True aplica la transformación de rangos de Conover e Iman (1981): ANOVA sobre rangos,
               alternativa no paramétrica cuando no hay normalidad.
    Devuelve la tabla con F, p, eta² parcial y omega² parcial (tamaños de efecto).
    """
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm

    d = df[[variable] + factores].dropna().copy()
    y = "_y"
    d[y] = stats.rankdata(d[variable]) if rangos else d[variable].astype(float)
    formula = f"{y} ~ " + " * ".join(f"C({f}, Sum)" if tipo == 3 else f"C({f})" for f in factores)
    modelo = smf.ols(formula, data=d).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tabla = anova_lm(modelo, typ=tipo, robust=robusto)
    tabla = tabla.rename(index=lambda s: s.replace("C(", "").replace(", Sum)", "").replace(")", ""))
    if tipo == 3 and "Intercept" in tabla.index:
        tabla = tabla.drop(index="Intercept")
    ss_res = tabla.loc["Residual", "sum_sq"]
    df_res = tabla.loc["Residual", "df"]
    ms_res = ss_res / df_res
    n = len(d)
    efectos = tabla.index != "Residual"
    tabla["eta2_parcial"] = np.nan
    tabla["omega2_parcial"] = np.nan
    tabla.loc[efectos, "eta2_parcial"] = tabla.loc[efectos, "sum_sq"] / (tabla.loc[efectos, "sum_sq"] + ss_res)
    tabla.loc[efectos, "omega2_parcial"] = ((tabla.loc[efectos, "sum_sq"] - tabla.loc[efectos, "df"] * ms_res) /
                                            (tabla.loc[efectos, "sum_sq"] + (n - tabla.loc[efectos, "df"]) * ms_res)).clip(lower=0)
    tabla.insert(0, "variable", variable)
    tabla.index.name = "fuente"
    return tabla.reset_index(), modelo


def anova_varias(df, variables, factores, **kw):
    """Aplica anova_factorial a varias variables y devuelve una tabla larga."""
    return pd.concat([anova_factorial(df, v, factores, **kw)[0] for v in variables], ignore_index=True)


def welch_anova(df, variable, grupo):
    """ANOVA de una vía de Welch (no asume varianzas iguales)."""
    grupos = [g[variable].dropna().values for _, g in df.groupby(grupo, observed=True)]
    k = len(grupos)
    n = np.array([len(g) for g in grupos]); m = np.array([g.mean() for g in grupos])
    v = np.array([g.var(ddof=1) for g in grupos]); w = n / v
    mw = (w * m).sum() / w.sum()
    a = (w * (m - mw) ** 2).sum() / (k - 1)
    tmp = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    b = 1 + 2 * (k - 2) / (k**2 - 1) * tmp
    F = a / b
    df2 = (k**2 - 1) / (3 * tmp)
    return F, k - 1, df2, stats.f.sf(F, k - 1, df2)


# ----------------------------------------------------------------------------------------------
# Comparaciones C vs U con corrección por comparaciones múltiples
# ----------------------------------------------------------------------------------------------
def comparar_clases(df, variables, clase="clase", positivo="C", negativo="U", estrato=None,
                    n_boot=1000, metodo_ajuste="holm"):
    """Para cada variable (y cada estrato, p. ej. superficie): Welch t, Mann-Whitney, Brown-Forsythe
    (¿difiere la dispersión?), delta de Cliff con IC bootstrap, AUC univariada y g de Hedges.
    Los p-valores se ajustan por comparaciones múltiples (Holm por defecto; 'fdr_bh' = Benjamini-Hochberg)."""
    from statsmodels.stats.multitest import multipletests

    estratos = [(None, df)] if estrato is None else list(df.groupby(estrato, observed=True))
    rng = np.random.default_rng(SEED)
    filas = []
    for e, sub in estratos:
        for v in variables:
            x = sub.loc[sub[clase] == positivo, v].dropna().values
            y = sub.loc[sub[clase] == negativo, v].dropna().values
            if len(x) < 3 or len(y) < 3:
                continue
            d = cliff_delta(x, y)
            bs = [cliff_delta(rng.choice(x, len(x)), rng.choice(y, len(y))) for _ in range(n_boot)]
            fila = {"variable": v, "n_C": len(x), "n_U": len(y),
                    "media_C": x.mean(), "media_U": y.mean(),
                    "desv_C": x.std(ddof=1), "desv_U": y.std(ddof=1),
                    "p_Welch": stats.ttest_ind(x, y, equal_var=False).pvalue,
                    "p_MannWhitney": stats.mannwhitneyu(x, y, alternative="two-sided").pvalue,
                    "p_BrownForsythe": stats.levene(x, y, center="median").pvalue,
                    "g_Hedges": hedges_g(x, y),
                    "delta_Cliff": d, "delta_IC95": f"[{np.quantile(bs, .025):.2f}, {np.quantile(bs, .975):.2f}]",
                    "magnitud": magnitud_cliff(d),
                    "AUC_univariada": max((d + 1) / 2, 1 - (d + 1) / 2)}
            if estrato is not None:
                fila = {estrato if isinstance(estrato, str) else "estrato": e, **fila}
            filas.append(fila)
    res = pd.DataFrame(filas)
    for col in ["p_Welch", "p_MannWhitney", "p_BrownForsythe"]:
        res[col + "_aj"] = multipletests(res[col], method=metodo_ajuste)[1]
    return res


# ----------------------------------------------------------------------------------------------
# Componentes de varianza: ¿cuánta variabilidad viene de la foto original?
# ----------------------------------------------------------------------------------------------
def icc_anova(residuos, grupos):
    """ICC(1) por el método de momentos del ANOVA de una vía de efectos aleatorios (admite grupos de tamaño
    desigual): σ²_grupo = (MSB − MSW)/n0, con n0 = (N − Σn_i²/N)/(k − 1)."""
    d = pd.DataFrame({"r": np.asarray(residuos, float), "g": np.asarray(grupos)})
    k, N = d.g.nunique(), len(d)
    ni = d.groupby("g").size().values
    medias = d.groupby("g").r.mean()
    ssb = (ni * (medias.values - d.r.mean()) ** 2).sum()
    ssw = ((d.r - d.g.map(medias)) ** 2).sum()
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - (ni ** 2).sum() / N) / (k - 1)
    var_g = max((msb - msw) / n0, 0.0)
    return var_g, msw


def icc_por_grupo(df, variable, grupo="id_foto", fijos="C(superficie) * C(clase)", reml=True):
    """Fracción de la variabilidad (no explicada por los efectos fijos) que se debe a pertenecer al mismo grupo.

    Modelo:  variable ~ fijos + (1 | grupo).
    ICC = σ²_grupo / (σ²_grupo + σ²_residual). ICC alto ⇒ los recortes de una foto se parecen entre sí ⇒
    partir al azar por recorte filtra información (fuga).
    Se estima de dos formas: (1) modelo lineal mixto por REML (statsmodels MixedLM) y (2) método de momentos
    del ANOVA de efectos aleatorios sobre los residuos del modelo de efectos fijos. Si REML no converge se
    informa NaN y se usa la estimación por momentos. reml=False usa solo momentos (mucho más rápido)."""
    import statsmodels.formula.api as smf

    cols = [variable, grupo] + [c for c in ("superficie", "clase") if c in df]
    d = df[cols].dropna().copy()
    d["_y"] = (d[variable] - d[variable].mean()) / (d[variable].std() or 1.0)
    # (2) Momentos, sobre residuos de los efectos fijos
    resid = smf.ols(f"_y ~ {fijos}", d).fit().resid
    vg_m, ve_m = icc_anova(resid, d[grupo])
    # (1) REML
    icc_reml = np.nan
    for metodo in (("lbfgs", "powell", "nm") if reml else ()):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = smf.mixedlm(f"_y ~ {fijos}", d, groups=d[grupo]).fit(reml=True, method=metodo)
            vg, ve = float(m.cov_re.iloc[0, 0]), float(m.scale)
            if np.isfinite(vg) and np.isfinite(ve) and ve > 0:
                icc_reml = vg / (vg + ve)
                break
        except Exception:
            continue
    icc_m = vg_m / (vg_m + ve_m) if (vg_m + ve_m) > 0 else np.nan
    return {"variable": variable, "ICC_REML": icc_reml, "ICC_momentos": icc_m,
            "ICC": icc_reml if np.isfinite(icc_reml) else icc_m,
            "n_fotos": d[grupo].nunique(), "n": len(d)}


# ----------------------------------------------------------------------------------------------
# Comparación de clasificadores
# ----------------------------------------------------------------------------------------------
def ttest_remuestreo_corregido(a, b, n_train, n_test):
    """t de Student corregida de Nadeau y Bengio (2003) para comparar dos modelos con las MISMAS particiones de
    validación cruzada. Corrige la varianza porque los conjuntos de entrenamiento se solapan entre pliegues.
    a, b: métricas por pliegue. Devuelve (diferencia media, t, p bilateral)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return d.mean(), np.inf if d.mean() != 0 else 0.0, 0.0 if d.mean() != 0 else 1.0
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    return d.mean(), t, 2 * stats.t.sf(abs(t), J - 1)


def friedman_nemenyi(tabla_scores, alpha=0.05):
    """Prueba de Friedman (bloques = pliegues/particiones, tratamientos = modelos) y diferencia crítica de
    Nemenyi (Demšar, 2006). tabla_scores: DataFrame filas = bloques, columnas = modelos (mayor = mejor).
    Devuelve (estadístico, p, rangos medios, diferencia crítica)."""
    datos = tabla_scores.dropna()
    N, k = datos.shape
    chi2, p = stats.friedmanchisquare(*[datos[c].values for c in datos.columns])
    rangos = datos.rank(axis=1, ascending=False).mean().sort_values()
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    return chi2, p, rangos, cd


def mcnemar(y, pred_a, pred_b):
    """Prueba de McNemar (exacta si hay pocos desacuerdos) entre dos clasificadores sobre el mismo conjunto."""
    from statsmodels.stats.contingency_tables import mcnemar as _mc

    y, a, b = map(np.asarray, (y, pred_a, pred_b))
    ca, cb = a == y, b == y
    t = [[np.sum(ca & cb), np.sum(ca & ~cb)], [np.sum(~ca & cb), np.sum(~ca & ~cb)]]
    exacta = (t[0][1] + t[1][0]) < 25
    r = _mc(t, exact=exacta, correction=not exacta)
    return {"a_bien_b_mal": t[0][1], "a_mal_b_bien": t[1][0], "estadistico": r.statistic, "p": r.pvalue}


def bootstrap_por_grupo(y, score, grupos, metrica, n_boot=1000, seed=SEED, alpha=0.05):
    """IC de una métrica remuestreando GRUPOS (fotos) con reemplazo: respeta la dependencia entre recortes.
    metrica(y, score) -> float. Devuelve (valor, li, ls, muestras_bootstrap)."""
    y, score, grupos = np.asarray(y), np.asarray(score), np.asarray(grupos)
    unicos = np.unique(grupos)
    pos = {g: np.flatnonzero(grupos == g) for g in unicos}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([pos[g] for g in rng.choice(unicos, len(unicos))])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(metrica(y[idx], score[idx]))
    vals = np.array(vals)
    return metrica(y, score), np.quantile(vals, alpha / 2), np.quantile(vals, 1 - alpha / 2), vals


def formato_p(p):
    return "<0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")
