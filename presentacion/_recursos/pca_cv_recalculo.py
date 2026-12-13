import json, time, sys
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, recall_score
D = "/mnt/user-data/uploads/Trabajo-final/homework/salidas/"
SEED = 42
df = pd.read_csv(D+"particion.csv"); feats = pd.read_csv(D+"caracteristicas.csv.gz")
assert (feats.archivo.values == df.archivo.values).all()
SEL = json.load(open(D+"seleccion_caracteristicas.json"))
data = pd.concat([df, feats.drop(columns="archivo")], axis=1)
d = data[data.particion == "entrenamiento"].reset_index(drop=True)
y = d.etiqueta.values; fold = d.fold_cv.values; SUP = d.superficie.values
print(len(d), y.mean())
def sub_estrat(idx, n, r):
    if n is None or len(idx) <= n: return idx
    pos, neg = idx[y[idx]==1], idx[y[idx]==0]
    n_pos = int(round(n*len(pos)/len(idx)))
    return np.concatenate([r.choice(pos, n_pos, replace=False), r.choice(neg, n-n_pos, replace=False)])
def sub_may(idx, r):
    partes = []
    for s in np.unique(SUP[idx]):
        idx_s = idx[SUP[idx]==s]; pos, neg = idx_s[y[idx_s]==1], idx_s[y[idx_s]==0]
        partes += [pos, r.choice(neg, min(len(neg), len(pos)), replace=False)]
    return np.sort(np.concatenate(partes))
X = {"R1": d[SEL["R1_seleccion"]].values, "R2": d[SEL["R2_completa"]].values}
X["PCA15"] = X["R2"]
K = int(SEL["k_pca95_escalares"])
base = {
 "Regresión logística": [LogisticRegression(C=10, max_iter=3000)],
 "SVM RBF": [SVC(C=10, gamma=0.02, probability=True, random_state=SEED)],
 "Random Forest": [RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=5, n_jobs=4, random_state=SEED)],
 "KNN": [KNeighborsClassifier(n_neighbors=31, weights="distance", n_jobs=4)],
 "Árbol de decisión": [DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=SEED)],
}
escala = {"Regresión logística", "SVM RBF", "KNN"}
rows = []
for nombre, (est,) in base.items():
    for rep in ("R1", "R2", "PCA15"):
        if rep == "PCA15": m = make_pipeline(StandardScaler(), PCA(n_components=K, random_state=SEED), est)
        elif nombre in escala: m = make_pipeline(StandardScaler(), est)
        else: m = make_pipeline(est)
        t0 = time.time()
        for k in range(5):
            r = np.random.default_rng(SEED + k)
            tr = np.flatnonzero(fold != k); va = np.flatnonzero(fold == k)
            tr = sub_estrat(tr, 8000 if "SVM" in nombre else None, r)
            tr = sub_may(tr, r)
            mm = clone(m).fit(X[rep][tr], y[tr]); p = mm.predict_proba(X[rep][va])[:, 1]
            pr = (p >= .5).astype(int)
            rows.append(dict(modelo=nombre, rep=rep, fold=k, bal=balanced_accuracy_score(y[va], pr), F1=f1_score(y[va], pr),
                             sens=recall_score(y[va], pr), AUC=roc_auc_score(y[va], p)))
        print(nombre, rep, round(pd.DataFrame(rows).query("modelo==@nombre and rep==@rep").bal.mean(), 4), f"{time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv("/home/user/work/cv_pca15.csv", index=False)
