"""Inspection tables (knowledge/plans/Results Inspection.md) from a local mirror of runs. CPU only.

    python -m dml.report.inspection <root> > tables.md

<root> holds, per RUN_ID: m/<RUN_ID>.json (artifacts/metrics.json), r/<RUN_ID>.json (metadata/run.json),
ep/<RUN_ID>.jsonl (artifacts/eval/episodes.jsonl) and tl/<RUN_ID>.log (training logs).

Every evaluation is summarized on all shapes, the 12 training shapes and the 4 held-out shapes, with the
paper's metrics (decision 0011): turns per episode (main), CRR, survival time, success (the full 50 s with
no tilt, drift or fall), and how episodes end. Standard errors are over episodes (one run) or over training
seeds (the mean of several runs).
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

HELD = {"set_obj5_block", "set_obj10_thin_block_corner", "set_obj12_cylinder_corner", "set_obj14_irregular_block_cross"}
NOISE = r"(?:blobs|occlude|dropout|rgb_sensor|depth_sensor)\d"
SHIFT = r"(?:shift\d+cm|turn\d+deg)"


def classify(name: str) -> Optional[Dict[str, str]]:
    """Run name (RUN_ID without its timestamp) -> policy, seed, condition, objects; None if not an evaluation."""
    pats = [
        (rf"^noisefix_(?P<p>.+)_(?P<c>{NOISE})$", {"fix": "1"}),
        (rf"^noise_(?P<p>.+)_(?P<c>{NOISE})$", {}),
        (rf"^pnoise_(?P<p>.+)_(?P<c>{NOISE})$", {"persist": "1"}),  # one mask per episode (noise.persistent)
        (rf"^eval_cam_(?P<p>.+?)(?:_s(?P<seed>\d))?_(?P<c>{SHIFT})$", {}),
        (r"^h_(?P<p>.+?)(?:_s(?P<seed>\d))?$", {"c": "clean", "objects": "heldout"}),
        (r"^occl_(?P<p>.+)$", {"c": "occlude1-logged"}),
        (r"^vis_(?P<p>.+)_(?P<c>blind|object_hidden)$", {}),
        (r"^eval_depth_it5000b?_dml$", {"p": "depth-policy-v1", "c": "clean"}),
        (r"^eval_depth_clean_fix$", {"p": "depth-policy-v1", "c": "clean-fixcheck"}),
        (r"^eval_depth_it(?P<it>\d+)b$", {"c": "clean"}),
        (r"^eval_rgb_dino_act-3d-ho_s0_ep(?P<ep>\d+)$", {"p": "rgb_dino_act-3d", "c": "clean", "seed": "0ho"}),
        (r"^eval_(?P<p>(?:rgb|pc-control(?:-clamp)?)_.+?)_s(?P<seed>\d)(?:_ep(?P<ep>\d+))?$", {"c": "clean"}),
    ]
    for pat, extra in pats:
        m = re.match(pat, name)
        if m:
            d = {k: v for k, v in m.groupdict().items() if v is not None}
            d = {**extra, **d}
            if "it" in d:
                d["p"] = f"depth-policy-v1@it{d.pop('it')}"
            if "ep" in d:
                d["p"] = f"{d['p']}@ep{d.pop('ep')}"
            if d.pop("persist", None):
                d["c"] = f"persistent-{d['c']}"
            d.setdefault("seed", "0")
            d.setdefault("objects", "all")
            if "sweep" in d["p"]:
                return None
            return d
    return None


def stats(eps: List[dict]) -> Dict[str, float]:
    n = len(eps)
    if n == 0:
        return {"n": 0}
    r = np.array([e["reward"] for e in eps])
    t = np.array([e["rotation_turns"] for e in eps])
    s = np.array([e["seconds"] for e in eps])
    ok = np.array([e["causes"] == ["timeout"] for e in eps], dtype=float)
    out = {"n": n, "crr": r.mean(), "crr_se": r.std() / math.sqrt(n), "turns": t.mean(), "turns_se": t.std() / math.sqrt(n),
           "seconds": s.mean(), "success": ok.mean(), "success_se": math.sqrt(ok.mean() * (1 - ok.mean()) / n)}
    for c in ("tilt", "drift", "fall"):
        out[c] = float(np.mean([c in e["causes"] for e in eps]))
    return out


def load(root: Path):
    runs = []
    for f in sorted((root / "m").glob("*.json")):
        run_id = f.stem
        name = run_id[16:]
        c = classify(name)
        if c is None:
            continue
        epf = root / "ep" / f"{run_id}.jsonl"
        if not epf.exists():
            continue
        eps = [json.loads(line) for line in open(epf)]
        rec = {"run_id": run_id, "name": name, **c,
               "all": stats(eps),
               "train": stats([e for e in eps if e["object"] not in HELD]),
               "held": stats([e for e in eps if e["object"] in HELD]),
               "per_object": {o: stats([e for e in eps if e["object"] == o]) for o in sorted({e["object"] for e in eps})}}
        runs.append(rec)
    # a noisefix run replaces the noise run of the same policy and condition
    fixed = {(r["p"], r["c"]) for r in runs if r.get("fix")}
    runs = [r for r in runs if r.get("fix") or (r["p"], r["c"]) not in fixed or not r["name"].startswith("noise_")]
    return runs


def fmt(x, se=None, d=0):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.{d}f}" if se is None else f"{x:.{d}f} ± {se:.{d}f}"


def seed_mean(values: List[float]):
    v = np.array(values, dtype=float)
    return v.mean(), (v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float("nan"))


def table_clean(runs) -> str:
    rows = ["| Policy | Runs | Turns all | Turns train | Turns held-out | CRR all | CRR held-out | Success all | Success held-out | Survival (s) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    groups = defaultdict(list)
    for r in runs:
        if r["c"] == "clean" and r["objects"] == "all" and r["seed"] in ("0", "1", "2"):
            groups[r["p"]].append(r)
    for p in sorted(groups):
        g = groups[p]
        if len(g) == 1:
            a, t, h = g[0]["all"], g[0]["train"], g[0]["held"]
            rows.append(f"| {p} | 1 | {fmt(a['turns'], a['turns_se'], 2)} | {fmt(t['turns'], t['turns_se'], 2)} | "
                        f"{fmt(h['turns'], h['turns_se'], 2)} | {fmt(a['crr'], a['crr_se'])} | {fmt(h['crr'], h['crr_se'])} | "
                        f"{fmt(100 * a['success'], 100 * a['success_se'])}% | {fmt(100 * h['success'], 100 * h['success_se'])}% | {fmt(a['seconds'], d=1)} |")
        else:
            cols = []
            for split, key in (("all", "turns"), ("train", "turns"), ("held", "turns"), ("all", "crr"), ("held", "crr"),
                               ("all", "success"), ("held", "success")):
                m, se = seed_mean([x[split][key] for x in g])
                if key == "success":
                    cols.append(f"{fmt(100 * m, 100 * se)}%")
                else:
                    cols.append(fmt(m, se, 2 if key == "turns" else 0))
            cols.append(fmt(float(np.mean([x["all"]["seconds"] for x in g])), d=1))
            rows.append(f"| {p} | {len(g)} seeds | " + " | ".join(cols) + " |")
    return "\n".join(rows)


def table_heldout(runs) -> str:
    """One row per policy; with several seeds, turns per seed and the seed mean (SE over seeds), the rest averaged."""
    rows = ["| Policy | Seeds | Turns per seed | Turns | CRR | Success | Survival (s) | Tilt | Drift | Fall |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    groups = defaultdict(dict)
    for r in runs:
        if r["objects"] == "heldout" and r["c"] == "clean":
            groups[r["p"]][r["seed"]] = r  # a later run of the same seed replaces an earlier one
    for p in sorted(groups):
        g = [groups[p][k] for k in sorted(groups[p])]
        per_seed = " / ".join(f"{x['all']['turns']:.2f}" for x in g)
        if len(g) == 1:
            a = g[0]["all"]
            turns = fmt(a["turns"], a["turns_se"], 2)
        else:
            turns = fmt(*seed_mean([x["all"]["turns"] for x in g]), 2)
        avg = {k: float(np.mean([x["all"][k] for x in g])) for k in ("crr", "success", "seconds", "tilt", "drift", "fall")}
        rows.append(f"| {p} | {len(g)} | {per_seed} | {turns} | {fmt(avg['crr'])} | {fmt(100 * avg['success'])}% | "
                    f"{fmt(avg['seconds'], d=1)} | {avg['tilt']:.2f} | {avg['drift']:.2f} | {avg['fall']:.2f} |")
    return "\n".join(rows)


def table_conditions(runs, conds: List[str], pols: List[str], key="turns", split="all") -> str:
    idx = {(r["p"], r["c"]): r for r in runs if r["objects"] == "all" and r["seed"] in ("0",)}
    rows = ["| Policy | " + " | ".join(conds) + " |", "| --- |" + " --- |" * len(conds)]
    for p in pols:
        cells = []
        for c in conds:
            r = idx.get((p, c))
            cells.append("-" if r is None or r[split]["n"] == 0 else fmt(r[split][key], d=2 if key == "turns" else 0))
        rows.append(f"| {p} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def table_per_object(runs, pols: List[str]) -> str:
    idx = {r["p"]: r for r in runs if r["c"] == "clean" and r["objects"] == "all" and r["seed"] == "0"}
    objs = sorted({o for p in pols if p in idx for o in idx[p]["per_object"]}, key=lambda o: int(re.search(r"obj(\d+)", o).group(1)))
    short = [re.search(r"obj\d+", o).group() + ("*" if o in HELD else "") for o in objs]
    rows = ["| Policy (turns) | " + " | ".join(short) + " |", "| --- |" + " --- |" * len(objs)]
    for p in pols:
        if p not in idx:
            continue
        rows.append(f"| {p} | " + " | ".join(fmt(idx[p]["per_object"].get(o, {}).get("turns"), d=1) for o in objs) + " |")
    return "\n".join(rows)


def training_curves(root: Path) -> str:
    rows = ["| Training run | Epoch 1 val BC | Epoch 10 | Epoch 20 | Summary cos (1 - cos) ep 1 / 20 | Held-out BC ep 1 / 10 / 20 |",
            "| --- | --- | --- | --- | --- | --- |"]
    pat = re.compile(r"epoch (\d+)/\d+: val bc ([\d.]+), summary cos ([\d.]+)(?:; held-out bc ([\d.]+))?")
    for f in sorted((root / "tl").glob("*.log")):
        ep = {}
        for line in open(f, errors="ignore"):
            m = pat.search(line)
            if m:
                ep[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), m.group(4))
        if not ep:
            continue
        last = max(ep)
        g = lambda e, i: (fmt(ep[e][i], d=4) if e in ep and ep[e][i] is not None else "-")  # noqa: E731
        held = " / ".join(ep[e][2] if e in ep and ep[e][2] else "-" for e in (1, 10, last))
        rows.append(f"| {f.stem[16:]} | {g(1, 0)} | {g(10, 0)} | {g(last, 0)} | {g(1, 1)} / {g(last, 1)} | {held} |")
    return "\n".join(rows)


def main(root: str) -> None:
    root = Path(root)
    runs = load(root)
    grid = [f"rgb_{c}" for c in ("none_act", "none_act-3d", "dino_act", "dino_act-3d", "dino-da_act", "dino-da_act-3d")]
    noise_pols = ["depth-policy-v1"] + grid + ["rgb_none_act-expert", "rgb_dino-da_act-expert", "pc-control_act-expert"]
    persist_pols = ["depth-policy-v1", "rgb_none_act", "rgb_dino-da_act", "rgb_dino-da_act-3d"]
    noise_conds = ["clean"] + [f"blobs{i}" for i in range(3)] + [f"occlude{i}" for i in range(3)] + \
                  [f"dropout{i}" for i in range(5)] + [f"depth_sensor{i}" for i in range(3)] + [f"rgb_sensor{i}" for i in range(3)]
    print("## Clean evaluations (500 episodes over all 16 shapes; held-out = 4 shapes, about 123 episodes)\n")
    print(table_clean(runs))
    print("\n## Held-out-only evaluations (500 episodes on the 4 held-out shapes)\n")
    print(table_heldout(runs))
    for key in ("turns", "crr"):
        for split in ("all", "held"):
            print(f"\n## Noise: {key}, {split} shapes (seed 0)\n")
            print(table_conditions(runs, noise_conds, noise_pols, key, split))
    persist_conds = [f"{q}{c}" for c in [f"blobs{i}" for i in range(3)] + [f"dropout{i}" for i in range(5)]
                     for q in ("", "persistent-")]
    for key in ("turns", "crr"):
        print(f"\n## Noise, fresh mask every frame against one mask per episode (persistent-): {key}, all shapes (seed 0)\n")
        print(table_conditions(runs, ["clean"] + persist_conds, persist_pols, key, "all"))
    shift_conds = ["clean", "shift1cm", "shift2cm", "shift4cm", "turn2deg", "turn5deg", "turn10deg"]
    print("\n## Camera shifts: turns, all shapes (seed 0)\n")
    print(table_conditions(runs, shift_conds, ["depth-policy-v1"] + grid + ["rgb_dino-da-jitter_act"], "turns", "all"))
    print("\n## Vision removed: turns, all shapes\n")
    print(table_conditions(runs, ["clean", "blind", "object_hidden", "occlude1", "occlude1-logged"],
                           ["depth-policy-v1", "rgb_none_act", "rgb_dino-da_act", "rgb_none_act-expert", "rgb_dino-da_act-expert",
                            "pc-control_act", "pc-control_act-expert"], "turns", "all"))
    print("\n## Per shape, clean, turns (seed 0; * held-out)\n")
    print(table_per_object(runs, ["depth-policy-v1"] + grid + ["rgb_dino-da-frozen_act", "rgb_dino-da-frozen_act-3d",
                                                                "rgb_dino-da-vits_act-3d", "pc-control_act", "rgb_none_act-expert",
                                                                "rgb_dino-da_act-expert", "pc-control_act-expert"]))
    print("\n## Training curves\n")
    print(training_curves(root))


if __name__ == "__main__":
    main(sys.argv[1])
