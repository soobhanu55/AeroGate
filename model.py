"""The judge: estimates the hidden damage, how sure it is, and whether it knows this kind of part at all."""
import warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
OUT = Path(__file__).parent / "results"
NOT_INPUT = ("set", "no", "plies", "quasi", "impactor", "energy", "area", "noise", "cond")   # impactor and energy are unknown in real life
SPREAD = .35   # before any reference part: the scale of a new plate type may well be a third off

def load():
    d = pd.read_csv(OUT / "features.csv", dtype={"no": str})
    d["cond"] = d.set + " " + d.impactor + " " + d.energy.replace({3.3: 3.4}).astype(str)   # 3.3 and 3.35 J/mm are repeats
    return d

def inputs(d, unit=None):
    raw = [c for c in d.columns if c not in NOT_INPUT]
    unit = unit or {c: .005 if d[c].abs().median() < 1 else 1. for c in raw}
    x = pd.DataFrame({c: np.sign(d[c]) * np.log1p(d[c].abs() / unit[c]) for c in raw})
    x["plies"], x["quasi"] = d.plies / 8, d.quasi; x["pq"] = x.plies * x.quasi
    return x, unit

def folds(groups, n, seed):
    """Repeats of the same impact always stay on the same side."""
    u = np.random.default_rng(seed).permutation(np.unique(groups)); f = dict(zip(u, np.arange(len(u)) % n)); f = np.array([f[g] for g in groups])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(n)]

class Judge:
    """Works on the side length of the damage, sqrt(area)."""
    def fit(self, x, side, groups, seeds=1):
        x, groups = np.asarray(x, float), np.asarray(groups); self.scale = StandardScaler().fit(x); z = self.scale.transform(x)
        new = lambda: GaussianProcessRegressor(ConstantKernel(10) * RBF(5.) + WhiteKernel(1.), normalize_y=True, n_restarts_optimizer=1, random_state=0)
        r = []
        for seed in range(seeds):
            for a, b in folds(groups, 8, seed): m, s = new().fit(z[a], side[a]).predict(z[b], return_std=True); r.append((side[b] - m) / s)
        self.low, self.high = np.quantile(np.concatenate(r), [.05, .95])
        self.gp = new().fit(z, side); self.z = z
        near = [np.sort(np.linalg.norm(z[groups != g] - q, axis=1))[:3].mean() for q, g in zip(z, groups)]
        self.far = np.quantile(near, .98); return self
    def meet(self, x, side):
        """A new type of plate: a few reference parts with a known ultrasound result correct the scale. The doubt about the correction (v) stays in the range."""
        z = self.scale.transform(np.asarray(x, float)); m, s = self.gp.predict(z, return_std=True)
        v = 1 / (1 / SPREAD**2 + (m**2 / s**2).sum()); return {"scale": v * (1 / SPREAD**2 + (m * side / s**2).sum()), "v": v, "z": z}
    def __call__(self, x, plate=None):
        z = self.scale.transform(np.asarray(x, float)); m, s = self.gp.predict(z, return_std=True); known = self.z
        if plate: m, s, known = m * plate["scale"], np.sqrt(s**2 + plate["v"] * m**2), np.vstack([known, plate["z"]])
        d = np.sort(np.linalg.norm(z[:, None] - known[None], axis=2), axis=1)[:, :3].mean(1)
        area = lambda v: v.clip(0) ** 2
        return pd.DataFrame({"estimate": area(m), "low": area(m + s * self.low), "high": area(m + s * self.high), "unknown": d > self.far, "distance": d / self.far})

def verdict(j, limit):
    return np.select([j.unknown, j.high < limit, j.low > limit], ["ultrasound", "release", "hold"], "ultrasound")
