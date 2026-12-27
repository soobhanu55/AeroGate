"""Locks 12 impact conditions away, trains on the rest, tests once, and writes the model and the demo parts for the website."""
import json
from pathlib import Path
import cv2, numpy as np, pandas as pd
from features import DATA, describe, grid
from measure import REACH, damage, parts
from model import OUT, Judge, inputs, load, verdict
SITE = Path(__file__).parent / "site"

if __name__ == "__main__":
    d = load(); main = d.set != "ASTM"; rng = np.random.default_rng(2026)
    locked = [c for s in ("C8", "C24", "Q16", "Q24") for c in rng.choice(sorted(d.cond[d.set == s].unique()), 3, replace=False)]
    test, train = d.cond.isin(locked).values, (main & ~d.cond.isin(locked)).values
    x, unit = inputs(d[train]); judge = Judge().fit(x, np.sqrt(d.area[train].values), d.cond[train].values, seeds=3)
    g = judge.gp; c, l, n = g.kernel_.k1.k1.constant_value, g.kernel_.k1.k2.length_scale, g.kernel_.k2.noise_level
    r = judge(inputs(d[test], unit)[0]); t = d.area[test].values
    print(train.sum(), "parts to learn,", test.sum(), "locked:", locked); print("locked test: off by %.0f mm2," % np.abs(r.estimate - t).mean(), "unknown", int(r.unknown.sum()))
    for limit in (130, 200, 300, 500): v = verdict(r, limit); print("  limit", limit, "too damaged", (t > limit).sum(), "released by mistake", ((v == "release") & (t > limit)).sum(), "good released", ((v == "release") & (t <= limit)).sum(), "of", (t <= limit).sum())
    # Four of the larger plates, drawn at random, act as reference plates for that type
    big = d[~main & ~d.no.isin(["1", "9", "14"])].iloc[rng.choice(11, 4, replace=False)]; plate = judge.meet(inputs(big, unit)[0], np.sqrt(big.area.values)); rest = d[~main & ~d.no.isin(big.no)]; e = judge(inputs(rest, unit)[0], plate)
    print("larger plates, references", big.no.tolist(), "scale %.2f" % plate["scale"], "| other ten off by %.0f mm2" % np.abs(e.estimate.values - rest.area.values).mean(), "| released", rest.area.values[verdict(e, 300) == "release"], "of", rest.area.values)
    num = lambda a, k=6: np.round(np.asarray(a, float), k).tolist()
    K = np.linalg.inv(g.L_ @ g.L_.T)
    (SITE / "model.json").write_text(json.dumps({"features": list(x), "unit": unit, "mean": num(judge.scale.mean_, 9), "sd": num(judge.scale.scale_, 9), "train": num(judge.z), "alpha": num(g.alpha_, 10), "inverse": num(K, 7),
        "c": c, "l": l, "noise": n, "y_mean": float(g._y_train_mean), "y_sd": float(g._y_train_std), "low": judge.low, "high": judge.high, "far": judge.far, "plate": {"scale": plate["scale"], "v": plate["v"], "z": num(plate["z"])}}, separators=(",", ":")))
    # Demo parts: the first part of every locked condition, not picked by hand, and three larger plates; number 9 is picked to show what the reference plates change
    (SITE / "parts").mkdir(parents=True, exist_ok=True); demo = pd.concat([d[test].drop_duplicates("cond"), d[~main & d.no.isin(["1", "9", "14"])]]); shots = {(s, n): (a, k, c) for s, n, a, k, c in parts()}; out = []
    for _, p in demo.iterrows():
        astm = p.set == "ASTM"; name = f"{p.set.lower()}-{p.no}"
        z = np.load(DATA / "surface" / p.set / (f"Q24-{p.no}astm-after.npy" if astm else f"{name}-after.npy")); z, mm = grid(z, (97.985 if astm else 78.933) / z.shape[0])
        q = np.round((z - np.median(z)) * 1e4).clip(-32767, 32767).astype("<i2"); (SITE / "parts" / f"{name}.bin").write_bytes(q.tobytes())
        f = describe(q / 1e4, mm); row = pd.DataFrame([{**f, "plies": p.plies, "quasi": p.quasi}]); j = judge(inputs(row[[c for c in d.columns if c in row]], unit)[0]).iloc[0]
        a, k, c = shots[p.set, p.no]; area, _, m = damage(a, k, c, REACH); edge = m & ~cv2.erode(m.astype("u1"), np.ones((5, 5))).astype(bool); a = a.copy(); a[edge] = (255, 0, 255)
        cv2.imwrite(str(SITE / "parts" / f"{name}.jpg"), a[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])
        out.append({"id": name, "h": q.shape[0], "w": q.shape[1], "mm": mm, "plies": int(p.plies), "quasi": int(p.quasi), "impactor": p.impactor, "energy": p.energy, "area": p.area, "other_standard": bool(astm), "scan_mm": round(a.shape[1] * k, 1),
                    "with_references": {k: (bool(v) if k == "unknown" else float(v)) for k, v in judge(inputs(row[[c for c in d.columns if c in row]], unit)[0], plate).iloc[0].items()} if astm else None,
                    "expect": {**{k: float(v) for k, v in f.items() if k != "noise"}, **{k: (bool(v) if k == "unknown" else float(v)) for k, v in j.items()}}})
        print(name, p.impactor, p.energy, "true", p.area, "| estimate %.0f, %.0f to %.0f" % (j.estimate, j.low, j.high), "unknown" if j.unknown else "", verdict(pd.DataFrame([j]), 300)[0])
    (SITE / "parts.json").write_text(json.dumps(out, separators=(",", ":")))
    r = pd.read_csv(OUT / "judged.csv"); r = r[r.test == "new impact 0"]
    (SITE / "judged.json").write_text(json.dumps([[a, round(e), round(lo), round(hi), int(u)] for a, e, lo, hi, u in zip(r.area, r.estimate, r.low, r.high, r.unknown)], separators=(",", ":")))
