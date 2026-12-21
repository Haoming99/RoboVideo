"""Linear-probe evaluation of real-vs-generated detection.

Protocols
  in_dist   train on all generators (train split), test on the test split;
            reported overall, per generator (its fakes vs all test reals) and per source
  logo      leave-one-generator-out: train without generator g, test on reals + g
  robust    the in_dist model scored on degraded copies of the test clips
            (pass --degraded name=cache_dir, prepared with robovideo.detection.prepare --crf/--downscale)

    python -m robovideo.detection.evaluate --cache outputs/pilot/cache --features handcrafted videomae \
        --degraded crf35=outputs/pilot/cache_crf35 half=outputs/pilot/cache_half --out outputs/pilot/results
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from robovideo.detection.metrics import summarize

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)


def load(cache: Path, feature: str):
    rows = [json.loads(l) for l in open(cache / "index.jsonl")]
    z = np.load(cache / f"features_{feature}.npz")
    pos = {c: i for i, c in enumerate(z["clip_id"])}
    rows = [r for r in rows if r["clip_id"] in pos]
    X = z["X"][[pos[r["clip_id"]] for r in rows]]
    return rows, X


def fit(X: np.ndarray, y: np.ndarray, Xv: np.ndarray, yv: np.ndarray):
    best, best_auc = None, -1.0
    for C in C_GRID:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))
        m.fit(X, y)
        if len(set(yv)) < 2:
            return m
        auc = summarize(yv, m.predict_proba(Xv)[:, 1]).get("auc", 0.0)
        if auc > best_auc:
            best, best_auc = m, auc
    return best


def mask(rows, **cond) -> np.ndarray:
    return np.array([all(r[k] in v if isinstance(v, (set, list, tuple)) else r[k] == v
                         for k, v in cond.items()) for r in rows])


def evaluate_feature(cache: Path, feature: str, degraded: dict[str, Path]) -> dict:
    rows, X = load(cache, feature)
    y = np.array([r["label"] for r in rows])
    tr, va, te = (mask(rows, split=s) for s in ("train", "val", "test"))
    gens = sorted({r["generator"] for r in rows if r["label"] == 1})
    sources = sorted({r["source"] for r in rows})
    res: dict = {"feature": feature, "generators": gens}

    model = fit(X[tr], y[tr], X[va], y[va])
    s = model.predict_proba(X[te])[:, 1]
    te_rows = [r for r, m in zip(rows, te) if m]
    yt = y[te]
    res["in_dist"] = {"all": summarize(yt, s)}
    for g in gens:
        m = mask(te_rows, generator={"real", g})
        res["in_dist"][g] = summarize(yt[m], s[m])
    for src in sources:
        m = mask(te_rows, source=src)
        res["in_dist"][f"source:{src}"] = summarize(yt[m], s[m])

    res["logo"] = {}
    if len(gens) > 1:
        for g in gens:
            keep_tr = tr & ~mask(rows, generator=g)
            keep_va = va & ~mask(rows, generator=g)
            mg = fit(X[keep_tr], y[keep_tr], X[keep_va], y[keep_va])
            m = te & mask(rows, generator={"real", g})
            res["logo"][g] = summarize(y[m], mg.predict_proba(X[m])[:, 1])

    res["robust"] = {}
    for name, dcache in degraded.items():
        drows, DX = load(dcache, feature)
        dm = mask(drows, split="test")
        res["robust"][name] = summarize(np.array([r["label"] for r in drows])[dm], model.predict_proba(DX[dm])[:, 1])
    return res


def to_markdown(results: list[dict]) -> str:
    lines = ["| Feature | Protocol | Test set | AUC | Acc | TPR@1%FPR | n |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        for proto in ("in_dist", "logo", "robust"):
            for k, m in r.get(proto, {}).items():
                lines.append(f"| {r['feature']} | {proto} | {k} | {m.get('auc', float('nan')):.3f} | "
                             f"{m['acc']:.3f} | {m.get('tpr@1%fpr', float('nan')):.3f} | {m['n']} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True)
    p.add_argument("--features", nargs="+", required=True)
    p.add_argument("--degraded", nargs="*", default=[], help="name=cache_dir pairs")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    degraded = dict(kv.split("=", 1) for kv in a.degraded)
    degraded = {k: Path(v) for k, v in degraded.items()}
    results = [evaluate_feature(Path(a.cache), f, degraded) for f in a.features]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out / "results.json", "w"), indent=2)
    md = to_markdown(results)
    (out / "results.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
