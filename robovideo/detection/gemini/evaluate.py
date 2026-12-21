"""Score Gemini results against the dataset labels.

    python -m robovideo.detection.gemini.evaluate --dataset release/robovideo_rvg_v0 \
        --results outputs/gemini/gemini-3.8-flash/single_v1.jsonl --out outputs/gemini/report_flash

Writes report.md, metrics.json, scores.csv (one row per clip) and evidence.csv.
Confidence intervals: 95% cluster bootstrap over real-clip groups (a real clip and its
generated twins are resampled together), 2000 resamples.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from robovideo.detection.gemini.prompts import CATEGORIES

N_BOOT = 2000


# ------------------------------------------------------------------ metrics

def auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC AUC via the rank statistic (ties count half)."""
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def tpr_at_fpr(y: np.ndarray, s: np.ndarray, fpr: float) -> float:
    neg = np.sort(s[y == 0])
    if len(neg) == 0 or (y == 1).sum() == 0:
        return float("nan")
    thr = neg[min(len(neg) - 1, int(math.ceil((1 - fpr) * len(neg))) - 1)] if len(neg) else 1.0
    return float((s[y == 1] > thr).mean())


def ece(y: np.ndarray, s: np.ndarray, bins: int = 10) -> float:
    idx = np.minimum((s * bins).astype(int), bins - 1)
    return float(sum(abs(s[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def point_metrics(y: np.ndarray, s: np.ndarray) -> dict:
    pred = s >= 0.5
    tpr = pred[y == 1].mean() if (y == 1).any() else float("nan")
    tnr = (~pred[y == 0]).mean() if (y == 0).any() else float("nan")
    return {"auc": auc(y, s), "acc": float((pred == y).mean()), "balanced_acc": float((tpr + tnr) / 2),
            "tpr@0.5": float(tpr), "fpr@0.5": float(1 - tnr), "tpr@5%fpr": tpr_at_fpr(y, s, 0.05),
            "brier": float(((s - y) ** 2).mean()), "ece": ece(y, s)}


def cluster_bootstrap(rows: list[dict], fn, seed: int = 0) -> tuple[dict, dict]:
    """fn(rows) -> dict of metrics; returns (point, {metric: [lo, hi]})."""
    point = fn(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r["pair_key"]].append(r)
    keys = list(groups)
    rng = np.random.default_rng(seed)
    samples = defaultdict(list)
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(keys), len(keys))
        res = fn([r for k in pick for r in groups[keys[k]]])
        for m, v in res.items():
            if isinstance(v, float) and not math.isnan(v):
                samples[m].append(v)
    ci = {m: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for m, v in samples.items() if v}
    return point, ci


# ------------------------------------------------------------------ loading

def load_results(path: Path) -> list[dict]:
    latest = {}
    for line in open(path):
        r = json.loads(line)
        if r["key"] not in latest or latest[r["key"]].get("error"):
            latest[r["key"]] = r
    return list(latest.values())


def clip_score(parsed: dict | None) -> float | None:
    if not parsed:
        return None
    v = parsed.get("p_generated")
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return min(1.0, max(0.0, v / 100.0 if 1.0 < v <= 100.0 else v))


# ------------------------------------------------------------------ protocols

def eval_single(results: list[dict], labels: dict) -> tuple[dict, list[dict], list[dict]]:
    per_clip = defaultdict(list)
    failures = Counter()
    evidence_rows = []
    for r in results:
        bid = r["blind_ids"][0]
        s = clip_score(r.get("parsed"))
        lab = labels[bid]
        if s is None:
            failures[lab["generator"]] += 1
            continue
        per_clip[bid].append(s)
        for ev in (r["parsed"].get("evidence") or []):
            if isinstance(ev, dict):
                cat = ev.get("category") if ev.get("category") in CATEGORIES else "other"
                evidence_rows.append({"blind_id": bid, "label": lab["label"], "generator": lab["generator"],
                                      "source": lab["source"], "category": cat, "time_s": ev.get("time_s"),
                                      "description": ev.get("description", "")})
    rows = [{**labels[b], "y": int(labels[b]["label"] == "generated"), "score": float(np.mean(v)),
             "n_samples": len(v), "score_std": float(np.std(v))} for b, v in per_clip.items()]

    def fn(rs):
        y = np.array([r["y"] for r in rs])
        s = np.array([r["score"] for r in rs])
        return point_metrics(y, s)

    gens = sorted({r["generator"] for r in rows if r["y"] == 1})
    sources = sorted({r["source"] for r in rows})
    out = {"n_clips_scored": len(rows), "failures_by_generator": dict(failures), "breakdown": {}}

    def add(name, subset):
        if len({r["y"] for r in subset}) == 2:
            pt, ci = cluster_bootstrap(subset, fn)
            out["breakdown"][name] = {"n_real": sum(r["y"] == 0 for r in subset),
                                      "n_generated": sum(r["y"] == 1 for r in subset), "metrics": pt, "ci95": ci}

    add("all", rows)
    for g in gens:
        add(f"generator={g}", [r for r in rows if r["generator"] in ("real", g)])
    for src in sources:
        add(f"source={src}", [r for r in rows if r["source"] == src])
        for g in gens:
            add(f"source={src},generator={g}", [r for r in rows if r["source"] == src and r["generator"] in ("real", g)])
    if any(r["n_samples"] > 1 for r in rows):
        out["mean_score_std_across_samples"] = float(np.mean([r["score_std"] for r in rows]))
    return out, rows, evidence_rows


def eval_pair(results: list[dict], labels: dict) -> tuple[dict, list[dict], list[dict]]:
    rows, evidence_rows, failures = [], [], Counter()
    for r in results:
        gen_bid = r["blind_ids"][0] if r["generated_position"] == "A" else r["blind_ids"][1]
        lab = labels[gen_bid]
        p = r.get("parsed") or {}
        choice = str(p.get("generated", "")).strip().upper()[:1]
        if choice not in ("A", "B"):
            failures[lab["generator"]] += 1
            continue
        rows.append({**lab, "correct": int(choice == r["generated_position"]), "choice": choice,
                     "confidence": p.get("confidence")})
        for ev in (p.get("evidence") or []):
            if isinstance(ev, dict):
                vid = str(ev.get("video", "")).upper()[:1]
                evidence_rows.append({"blind_id": gen_bid, "label": "generated" if vid == r["generated_position"] else "real",
                                      "generator": lab["generator"], "source": lab["source"],
                                      "category": ev.get("category") if ev.get("category") in CATEGORIES else "other",
                                      "time_s": ev.get("time_s"), "description": ev.get("description", "")})

    def fn(rs):
        return {"accuracy": float(np.mean([r["correct"] for r in rs])) if rs else float("nan"),
                "chose_A": float(np.mean([r["choice"] == "A" for r in rs])) if rs else float("nan")}

    out = {"n_pairs_scored": len(rows), "failures_by_generator": dict(failures), "breakdown": {}}
    gens = sorted({r["generator"] for r in rows})
    sources = sorted({r["source"] for r in rows})
    subsets = {"all": rows, **{f"generator={g}": [r for r in rows if r["generator"] == g] for g in gens},
               **{f"source={s}": [r for r in rows if r["source"] == s] for s in sources},
               **{f"source={s},generator={g}": [r for r in rows if r["source"] == s and r["generator"] == g]
                  for s in sources for g in gens}}
    for name, sub in subsets.items():
        if sub:
            pt, ci = cluster_bootstrap(sub, fn)
            out["breakdown"][name] = {"n": len(sub), "metrics": pt, "ci95": ci}
    return out, rows, evidence_rows


# ------------------------------------------------------------------ report

def evidence_table(evidence_rows: list[dict], rows: list[dict], protocol: str) -> list[str]:
    """Share of clips (per group) whose evidence names each category."""
    clips = defaultdict(set)
    for r in rows:
        grp = r["generator"] if protocol == "pair" or r["label"] == "generated" else "real"
        clips[grp].add(r["blind_id"])
    hits = defaultdict(lambda: defaultdict(set))
    for e in evidence_rows:
        grp = "real" if e["label"] == "real" else e["generator"]
        hits[grp][e["category"]].add(e["blind_id"])
    groups = sorted(clips) if protocol == "single" else sorted(hits)
    cats = [c for c in CATEGORIES + ["other"] if any(hits[g][c] for g in groups)]
    lines = ["| Category | " + " | ".join(groups) + " |", "| --- |" + " --- |" * len(groups)]
    for c in cats:
        cells = [f"{len(hits[g][c]) / max(1, len(clips[g]) if protocol == 'single' else len(rows)):.0%}" for g in groups]
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    return lines


def fmt(pt: dict, ci: dict, m: str) -> str:
    v = pt.get(m, float("nan"))
    if m in ci:
        return f"{v:.3f} [{ci[m][0]:.3f}, {ci[m][1]:.3f}]"
    return f"{v:.3f}"


def report(protocol: str, metrics: dict, rows: list[dict], evidence_rows: list[dict], model: str) -> str:
    out = [f"# Gemini detection report: {model}, protocol `{protocol}`", ""]
    if protocol == "single":
        out += [f"Clips scored: {metrics['n_clips_scored']}. Unparseable or failed replies by group: "
                f"{metrics['failures_by_generator'] or 'none'}.", "",
                "| Subset | n real / gen | AUC [95% CI] | Balanced acc @0.5 | TPR@5%FPR | FPR @0.5 | ECE |",
                "| --- | --- | --- | --- | --- | --- | --- |"]
        for name, b in metrics["breakdown"].items():
            pt, ci = b["metrics"], b["ci95"]
            out.append(f"| {name} | {b['n_real']} / {b['n_generated']} | {fmt(pt, ci, 'auc')} | "
                       f"{fmt(pt, ci, 'balanced_acc')} | {pt['tpr@5%fpr']:.3f} | {pt['fpr@0.5']:.3f} | {pt['ece']:.3f} |")
    else:
        out += [f"Pairs scored: {metrics['n_pairs_scored']}. Failed replies: {metrics['failures_by_generator'] or 'none'}. "
                "Chance = 0.5; `chose A` far from 0.5 means position bias.", "",
                "| Subset | n | Accuracy [95% CI] | chose A |", "| --- | --- | --- | --- |"]
        for name, b in metrics["breakdown"].items():
            out.append(f"| {name} | {b['n']} | {fmt(b['metrics'], b['ci95'], 'accuracy')} | {b['metrics']['chose_A']:.2f} |")
    out += ["", "## Evidence categories", "",
            "Share of clips whose stated evidence names each category"
            + (" (columns: real clips, and generated clips per model)." if protocol == "single" else "."), ""]
    out += evidence_table(evidence_rows, rows, protocol)
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    labels = {l["blind_id"]: l for l in (json.loads(x) for x in open(Path(a.dataset) / "labels.jsonl"))}
    results = load_results(Path(a.results))
    protocol = results[0]["protocol"]
    model = results[0]["model"]
    metrics, rows, ev = (eval_single if protocol == "single" else eval_pair)(results, labels)
    metrics.update(model=model, protocol=protocol, prompt_version=results[0]["prompt_version"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(metrics, open(out / "metrics.json", "w"), indent=2)
    for name, data in (("scores.csv", rows), ("evidence.csv", ev)):
        if data:
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    md = report(protocol, metrics, rows, ev, model)
    (out / "report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
