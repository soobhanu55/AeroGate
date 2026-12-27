"""Counts what matters: damaged parts released by mistake, on impacts, impactors, plates and sizes the judge has never seen."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from model import OUT, Judge, folds, inputs, load, verdict
D = load(); X, _ = inputs(D); SIDE = np.sqrt(D.area.values); MAIN = np.where(D.set != "ASTM")[0]; ASTM = np.where(D.set == "ASTM")[0]

def run(job):
    name, a, b = job; j = Judge().fit(X.iloc[a], SIDE[a], D.cond.values[a])(X.iloc[b])
    j.insert(0, "test", name); j["part"], j["area"] = [f"{s} {n}" for s, n in zip(D.set.values[b], D.no.values[b])], D.area.values[b]; return j

if __name__ == "__main__":
    left = lambda col: [(MAIN[D[col].values[MAIN] != v], MAIN[D[col].values[MAIN] == v]) for v in D[col].values[MAIN][np.sort(np.unique(D[col].values[MAIN], return_index=True)[1])]]
    jobs = [(f"new impact {s}", MAIN[a], MAIN[b]) for s in range(3) for a, b in folds(D.cond.values[MAIN], 10, s)]
    jobs += [("new impactor shape", *s) for s in left("impactor")] + [("new plate type", *s) for s in left("set")] + [("larger plates, harder impacts", MAIN, ASTM)]
    with ProcessPoolExecutor(4) as p: r = pd.concat(p.map(run, jobs))
    r.round(1).to_csv(OUT / "judged.csv", index=False); rows = []
    for t, g in r.groupby("test", sort=False):
        for limit in (130, 200, 300, 500):
            v, bad = verdict(g, limit), g.area > limit
            rows.append({"test": t, "limit": limit, "parts": len(g), "too damaged": bad.sum(), "released by mistake": ((v == "release") & bad).sum(), "good parts released": f"{((v == 'release') & ~bad).sum() / (~bad).sum():.0%}",
                         "held": (v == "hold").sum(), "held but good": ((v == "hold") & ~bad).sum(), "unknown": f"{g.unknown.mean():.0%}", "error mm2": round((g.estimate - g.area).abs().mean())})
    t = pd.DataFrame(rows); t.to_csv(OUT / "evaluation.csv", index=False); print(t.to_string(index=False))
