"""Can the surface tell what is inside? Models against plain rules, always tested on impacts the model has not seen."""
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor as GP
from sklearn.gaussian_process.kernels import RBF, WhiteKernel as WK, ConstantKernel as CK
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline as P
from sklearn.preprocessing import StandardScaler as S, PolynomialFeatures as PF
from scipy.stats import spearmanr
from model import inputs, load
D = load(); X, _ = inputs(D)
main = (D.set != "ASTM").values; y = np.sqrt(D.area.values)   # side length of the damage in mm
lay = ["plies", "quasi", "pq"]
gp = lambda: P(S(), GP(CK(10) * RBF(5.) + WK(1.), normalize_y=True, n_restarts_optimizer=1, random_state=0))
M = {"rule: average of the plate type": (lay, RidgeCV()), "rule: depth only": (["depth"], P(S(), PF(2), RidgeCV())), "rule: depth + plate type": (["depth"] + lay, P(S(), PF(2), RidgeCV(np.logspace(-2, 3, 12)))),
     "ridge, all numbers": (list(X), P(S(), RidgeCV(np.logspace(-1, 4, 20)))), "Gaussian process": (list(X), gp()), "extra trees": (list(X), ExtraTreesRegressor(500, min_samples_leaf=2, max_features=.5, random_state=0, n_jobs=4))}
def show(name, p, t):
    a, b = p.clip(0)**2, t**2; print(f"  {name:34s} off by {np.abs(a-b).mean():5.0f} mm2 (median {np.median(np.abs(a-b)):4.0f})  R2 {1-((p-t)**2).sum()/((t-t.mean())**2).sum():5.2f}  rank {spearmanr(p,t)[0]:.2f}")
if __name__ == "__main__":
    print(main.sum(), "parts,", D.cond[main].nunique(), "conditions, area", np.percentile(D.area[main], [0, 25, 50, 75, 100]).round())
    d = D[main]; m = d.groupby("cond").area; k = (m.transform("size") > 1).values; other = ((m.transform("sum") - d.area) / (m.transform("size") - 1).clip(1)).values
    print("Reference, repeats of the same impact differ:"); show("mean of the other repeats", np.sqrt(other[k]), y[main][k])
    for title, g in (("New impact condition", D.cond), ("New impactor shape", D.impactor), ("New plate type", D.set)):
        print(title)
        for n, (c, e) in M.items(): show(n, cross_val_predict(clone(e), X.loc[main, c], y[main], groups=g[main], cv=LeaveOneGroupOut()), y[main])
    print("Other test standard (ASTM, 14 parts, larger plates)")
    for n, (c, e) in M.items(): show(n, clone(e).fit(X.loc[main, c], y[main]).predict(X.loc[~main, c]), y[~main])
