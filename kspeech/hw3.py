"""HW3 analyses from the saved evaluation rows (no model is loaded). Exploratory unless stated otherwise.

    python -m kspeech.hw3                                   # default model, zero-shot -> results/hw3.json
    python -m kspeech.hw3 --model <name> [--shots 1] [--tasks nli]      # -> results/hw3_<tag>.json

Sections of the output, per task:
  quartet_inference  attitude effect (rude - affiliative) and interaction D with the expression quartet treated as
                     a sampled unit: per-quartet estimates, a t interval over quartet means, and a bootstrap that
                     resamples quartets and items together. Given for the four selected quartets and, when the
                     extension rows exist, for all ten quartets that passed validation.
  equivalence        95% and 90% bootstrap intervals of D and of the ending effect, and the smallest symmetric
                     margin each interval would still fit in.
  flip_baselines     share of items whose prediction changes between two prompts: affiliative -> rude within a
                     quartet, against affiliative -> another affiliative phrase and rude -> another rude phrase.
  conditions         accuracy and predicted-class shares of every prefix family on all items (N none, P, R, and
                     the task-irrelevant statements X negative), per phrase and pooled,
                     with same-item contrasts.
  generation         strict-format compliance of the control statements on the audit subset.
  quartet_features   surface features, rating means and effects per quartet, with rank correlations.
"""
import argparse, json, math, re
from pathlib import Path
from functools import lru_cache
import numpy as np
from .common import CFG, LABELS, ROOT, load_extension, load_stimuli, read_jsonl, run_tag, suffix

B, SEED = CFG["bootstrap_replicates"], CFG["seed"]
H = "YB"
NEG_MARKERS = ["아니", "없", "안 ", "못 ", "말든"]          # surface negation markers looked for in the rude phrase


# ---------------------------------------------------------------- resampling
def boot_dist(v, strata, seed=SEED):
    """Bootstrap means of v with items resampled within gold class (same draws as kspeech.analyze.boot)."""
    v, strata = np.asarray(v, float), np.asarray(strata)
    rng = np.random.default_rng(seed)
    tot = np.zeros(B)
    for c in np.unique(strata):
        x = v[strata == c]
        tot += x[rng.integers(0, len(x), size=(B, len(x)))].sum(1)
    return float(v.mean()), tot / len(v)


def summarize(est, means, extra=None):
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = (1 + int((np.abs(means - est) >= abs(est) - 1e-12).sum())) / (B + 1)
    return {"est": est, "lo": float(lo), "hi": float(hi), "p": float(p), **(extra or {})}


def boot(v, strata):
    return summarize(*boot_dist(v, strata), {"n": int(len(v))})


def boot_two_way(m, strata, seed=SEED):
    """m[item, unit]: resample units (quartets or phrases) and items (within class) in every replicate."""
    m, strata = np.asarray(m, float), np.asarray(strata)
    n, k = m.shape
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == c) for c in np.unique(strata)]
    means = np.empty(B)
    for b in range(B):
        col = m[:, rng.integers(0, k, k)].mean(1)
        means[b] = sum(col[g[rng.integers(0, len(g), len(g))]].sum() for g in groups) / n
    return summarize(float(m.mean()), means, {"n_items": int(n), "n_units": int(k)})


def _t_cdf(t, df):                              # Student t CDF by Simpson integration (no SciPy dependency)
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    f = lambda x: c * (1 + x * x / df) ** (-(df + 1) / 2)
    n, a = 20000, abs(t)
    h = a / n
    s = f(0) + f(a) + sum((4 if i % 2 else 2) * f(i * h) for i in range(1, n))
    return 0.5 + math.copysign(s * h / 3, t)


@lru_cache(maxsize=None)
def _t_crit(df, q=0.975):
    lo, hi = 0.0, 1000.0
    for _ in range(65):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _t_cdf(mid, df) < q else (lo, mid)
    return (lo + hi) / 2


def t_interval(unit_means):
    """Mean of k unit means with a t interval on k - 1 degrees of freedom (units as the only random factor)."""
    x = np.asarray(unit_means, float)
    k = len(x)
    est, se = float(x.mean()), float(x.std(ddof=1) / math.sqrt(k))
    t = est / se if se > 0 else float("inf")
    half = _t_crit(k - 1) * se
    return {"est": est, "lo": est - half, "hi": est + half, "se": se, "df": k - 1,
            "p": float(2 * (1 - _t_cdf(abs(t), k - 1))) if se > 0 else 0.0}


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)              # average ranks for ties
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    rx, ry = _avg_rank(x), _avg_rank(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def _avg_rank(v):
    order = np.argsort(v, kind="stable"); r = np.empty(len(v))
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


# ---------------------------------------------------------------- data
class Rows:
    """Scored rows of one task as arrays over the fixed item list."""

    def __init__(self, out, task, tag, stim):
        self.task, self.names = task, LABELS[task]
        self.items = read_jsonl(ROOT / "data" / f"{task}_main.jsonl")
        self.guids = [i["guid"] for i in self.items]
        self.lab = np.array([i["label"] for i in self.items])
        self.gen_mask = np.array([i["gen"] for i in self.items])
        gi = {g: n for n, g in enumerate(self.guids)}
        self.score = read_jsonl(Path(out) / f"main_score_{task}_{tag}.jsonl") + \
            read_jsonl(Path(out) / f"ext_score_{task}_{tag}.jsonl")
        self.gen = read_jsonl(Path(out) / f"main_gen_{task}_{tag}.jsonl") + \
            read_jsonl(Path(out) / f"ext_gen_{task}_{tag}.jsonl")
        if not self.score:
            raise SystemExit(f"no scored rows for {task} / {tag} in {out}")
        n = len(self.guids)
        self.pred, self.ntok, self.strict, self.gpred = {}, {}, {}, {}
        for r in self.score:
            if r["over_limit"]:
                continue
            k = (r["att"], r["q"])                       # q: quartet id, control id, or None (slot-based N / X)
            self.pred.setdefault(k, np.full((n, 2), np.nan))[gi[r["guid"]], H.index(r["ending"])] = r["pred"]
            self.ntok.setdefault(k, np.full((n, 2), np.nan))[gi[r["guid"]], H.index(r["ending"])] = r["n_tokens"]
        for r in self.gen:
            k = (r["att"], r["q"])
            self.strict.setdefault(k, np.full((n, 2), np.nan))[gi[r["guid"]], H.index(r["ending"])] = r["strict"]
            self.gpred.setdefault(k, np.full((n, 2), np.nan))[gi[r["guid"]], H.index(r["ending"])] = \
                -1 if r["pred"] is None else r["pred"]
        complete = lambda k: k in self.pred and not np.isnan(self.pred[k]).any()
        sel = [q["id"] for q in stim["quartets"]]
        ext = [q["id"] for q in stim.get("extra_quartets", [])]
        ok = lambda ids: all(complete(("P", q)) and complete(("R", q)) for q in ids)
        assert ok(sel), "main rows are incomplete"
        self.qsets = {"selected4": sel}
        if ext and ok(ext):
            self.qsets["passed10"] = sorted(sel + ext)
        self.families = {"X": [x["id"] for x in stim["controls"]]}
        for f, pool in stim.get("control_sets", {}).items():
            self.families[f] = [x["id"] for x in pool]
        self.families = {f: ids for f, ids in self.families.items() if all(complete((f, i)) for i in ids)}

    # value(att, unit)[item, ending] for an indicator f of the predicted class
    def val(self, att, unit, f="correct"):
        p = self.pred[(att, unit)]
        return (p == self.lab[:, None]).astype(float) if f == "correct" else (p == f).astype(float)

    def units(self, att, qset="selected4"):
        return [None] if att == "N" else self.qsets[qset] if att in "PR" else self.families[att]

    def cond(self, att, f="correct", qset="selected4"):
        """Per-item value averaged over endings and over the family's phrases."""
        return np.mean([self.val(att, u, f).mean(1) for u in self.units(att, qset)], 0)


# ---------------------------------------------------------------- analyses
def quartet_inference(R):
    out = {}
    for name, qids in R.qsets.items():
        c = np.stack([np.stack([R.val("P", q), R.val("R", q)], -1) for q in qids], 1)     # [item, q, ending, att]
        att = (c[..., 1] - c[..., 0]).mean(2)                                             # [item, q]  R - P
        d = (c[:, :, 0, 1] - c[:, :, 0, 0]) - (c[:, :, 1, 1] - c[:, :, 1, 0])             # [item, q]  D
        res = {}
        for key, m in (("attitude_R_minus_P", att), ("interaction_D", d)):
            res[key] = {"by_quartet": {q: boot(m[:, k], R.lab) for k, q in enumerate(qids)},
                        "items_only": boot(m.mean(1), R.lab),            # quartets held fixed (HW2 analysis)
                        "t_over_quartet_means": t_interval(m.mean(0)),   # quartets as the only sampled unit
                        "items_and_quartets": boot_two_way(m, R.lab)}    # both resampled
        out[name] = {"quartets": qids, **res}
    return out


def equivalence(R):
    qids = R.qsets["selected4"]
    c = np.stack([np.stack([R.val("P", q), R.val("R", q)], -1) for q in qids], 1)
    d = (c[:, :, 0, 1] - c[:, :, 0, 0]) - (c[:, :, 1, 1] - c[:, :, 1, 0])
    ending = (c[:, :, 0, :] - c[:, :, 1, :]).mean(2)

    def bounds(v):
        est, means = boot_dist(v, R.lab)
        l95, h95 = np.percentile(means, [2.5, 97.5]); l90, h90 = np.percentile(means, [5, 95])
        return {"est": est, "ci95": [float(l95), float(h95)], "ci90": [float(l90), float(h90)],
                "smallest_margin_ci95": float(max(abs(l95), abs(h95))),
                "smallest_margin_ci90": float(max(abs(l90), abs(h90)))}

    return {"prespecified_margin": CFG["practical_margin"], "interaction_D": bounds(d.mean(1)),
            "ending_effect": bounds(ending.mean(1)),
            "interaction_D_by_quartet": {q: bounds(d[:, k]) for k, q in enumerate(qids)}}


def flip_baselines(R):
    qids = R.qsets["selected4"]
    P = np.stack([R.pred[("P", q)] for q in qids], 1); Rr = np.stack([R.pred[("R", q)] for q in qids], 1)   # [item, q, h]
    N = R.pred[("N", None)]
    pairs = [(i, j) for i in range(len(qids)) for j in range(len(qids)) if i < j]
    cross = [(i, j) for i in range(len(qids)) for j in range(len(qids)) if i != j]
    per_item = {
        "P_to_R_same_quartet": (P != Rr).mean(1),                                          # [item, h]
        "P_to_P_other_quartet": np.mean([P[:, i] != P[:, j] for i, j in pairs], 0),
        "R_to_R_other_quartet": np.mean([Rr[:, i] != Rr[:, j] for i, j in pairs], 0),
        "P_to_R_other_quartet": np.mean([P[:, i] != Rr[:, j] for i, j in cross], 0),
        "N_to_P": (N[:, None, :] != P).mean(1), "N_to_R": (N[:, None, :] != Rr).mean(1)}
    out = {k: {**{h: float(v[:, hi].mean()) for hi, h in enumerate(H)}, "pooled": boot(v.mean(1), R.lab)}
           for k, v in per_item.items()}
    diff = lambda a, b: boot((per_item[a] - per_item[b]).mean(1), R.lab)
    out["contrasts"] = {
        "PR_same_minus_PP_other": diff("P_to_R_same_quartet", "P_to_P_other_quartet"),
        "PR_same_minus_RR_other": diff("P_to_R_same_quartet", "R_to_R_other_quartet"),
        "PR_other_minus_mean_PP_RR_other": boot(
            (per_item["P_to_R_other_quartet"] - (per_item["P_to_P_other_quartet"] + per_item["R_to_R_other_quartet"]) / 2
             ).mean(1), R.lab)}
    return out


def conditions(R):
    atts = ["N", "P", "R"] + list(R.families)
    fs = ["correct"] + list(range(len(R.names)))
    fname = lambda f: "accuracy" if f == "correct" else "share_" + R.names[f]
    out = {"families": {a: R.units(a) for a in atts},
           "pooled": {a: {fname(f): float(R.cond(a, f).mean()) for f in fs} for a in atts},
           "by_ending": {a: {h: {fname(f): float(np.mean([R.val(a, u, f)[:, hi] for u in R.units(a)]))
                                 for f in fs} for hi, h in enumerate(H)} for a in atts},
           "recall": {a: {R.names[c]: float(R.cond(a)[R.lab == c].mean()) for c in range(len(R.names))} for a in atts},
           "by_phrase": {a: {u: {fname(f): float(R.val(a, u, f).mean()) for f in fs} for u in R.units(a)}
                         for a in atts if a != "N"}}
    want = [("P", "N"), ("R", "N"), ("R", "P")] + [(f, b) for f in R.families for b in ("N", "P", "R")]
    out["contrasts"] = {f"{a}_minus_{b}": {fname(f): boot(R.cond(a, f) - R.cond(b, f), R.lab) for f in fs}
                        for a, b in want}
    out["phrase_minus_N"] = {a: {u: {fname(f): boot((R.val(a, u, f) - R.val("N", None, f)).mean(1), R.lab) for f in fs}
                                 for u in R.units(a)} for a in atts if a != "N"}
    return out


def generation(R):
    g = R.gen_mask
    out = {}
    for a in ["P", "R"] + list(R.families):
        ks = [(a, u) for u in R.units(a) if (a, u) in R.strict and not np.isnan(R.strict[(a, u)][g]).any()]
        if len(ks) != len(R.units(a)):
            continue
        strict = np.mean([R.strict[k][g].mean(1) for k in ks], 0)
        ext = np.mean([(R.gpred[k][g] >= 0).mean(1) for k in ks], 0)
        acc = np.mean([(R.gpred[k][g] == R.lab[g][:, None]).mean(1) for k in ks], 0)
        out[a] = {"n_items": int(g.sum()), "strict_format": float(strict.mean()), "extraction_rate": float(ext.mean()),
                  "extracted_accuracy": float(acc.mean()), "_strict": strict}
    for a in R.families:
        if a in out:
            for b in ("P", "R"):
                out[a][f"strict_minus_{b}"] = boot(out[a]["_strict"] - out[b]["_strict"], R.lab[g])
    for v in out.values():
        v.pop("_strict")
    return out


def quartet_features(R, stim, report):
    name = "passed10" if "passed10" in R.qsets else "selected4"
    qids = R.qsets[name]
    text = {q["id"]: q for q in stim["quartets"] + stim.get("extra_quartets", [])}
    syl = lambda s: len(re.findall(r"[가-힣]", s))
    rows = {}
    for q in qids:
        rude, aff = text[q]["R"]["Y"], text[q]["P"]["Y"]
        rep = report["quartets"][q]["cells"]
        mean2 = lambda cell, m: (rep["Y" + cell][m] + rep["B" + cell][m]) / 2
        flag = lambda f: max(rep[c]["flags"][f] for c in ("YR", "BR"))
        d = {"type": text[q].get("type"), "rude_phrase": rude,
             "syllables_rude": syl(rude), "syllables_affiliative": syl(aff), "syllable_diff_R_minus_P": syl(rude) - syl(aff),
             "token_diff_R_minus_P": float((R.ntok[("R", q)] - R.ntok[("P", q)]).mean()),
             "negation_marker": next((m.strip() for m in NEG_MARKERS if m in rude), None),
             "rated_rudeness_R": mean2("R", "rude"), "rated_negative_affect_R": mean2("R", "negaff"),
             "rated_intensity_R": mean2("R", "intensity"),
             "rudeness_contrast": (report["quartets"][q]["contrast_Y"] + report["quartets"][q]["contrast_B"]) / 2,
             "sarcasm_flags_max": flag("비꼼"), "competence_flags_max": flag("능력 비난·압박"),
             "effect_accuracy": float((R.val("R", q) - R.val("P", q)).mean())}
        for c, n in enumerate(R.names):
            d["effect_share_" + n] = float((R.val("R", q, c) - R.val("P", q, c)).mean())
        rows[q] = d
    for d in rows.values():
        d["directive"] = int(d["type"] == "A")
        d["negated"] = int(d["negation_marker"] is not None)
    feats = ["directive", "negated", "sarcasm_flags_max", "syllables_rude", "syllable_diff_R_minus_P", "token_diff_R_minus_P", "rated_rudeness_R",
             "rated_negative_affect_R", "rated_intensity_R", "rudeness_contrast", "competence_flags_max"]
    effects = [k for k in rows[qids[0]] if k.startswith("effect_")]
    rho = {f: {e: spearman([rows[q][f] for q in qids], [rows[q][e] for q in qids]) for e in effects} for f in feats}
    neg = [q for q in qids if rows[q]["negation_marker"]]; pos = [q for q in qids if not rows[q]["negation_marker"]]
    by_neg = {e: {"with_marker": float(np.mean([rows[q][e] for q in neg])) if neg else None,
                  "without_marker": float(np.mean([rows[q][e] for q in pos])) if pos else None} for e in effects}
    by_type = {typ: {e: float(np.mean([v[e] for v in rows.values() if v["type"]==typ]))
                     for e in effects} for typ in sorted({v["type"] for v in rows.values()})}
    return {"type_means": by_type, "quartet_set": name, "n_quartets": len(qids), "rows": rows, "spearman_rho": rho,
            "negation_marker_groups": {"with": neg, "without": pos, "mean_effects": by_neg}}


def analyze(out, task, tag):
    stim = load_extension(load_stimuli())
    R = Rows(out, task, tag, stim)
    report = json.loads((ROOT / "ratings" / "report.json").read_text(encoding="utf-8"))
    return {"n_items": len(R.guids), "quartet_sets": R.qsets, "control_families": R.families,
            "bootstrap_replicates": B, "quartet_inference": quartet_inference(R), "equivalence": equivalence(R),
            "flip_baselines": flip_baselines(R), "conditions": conditions(R), "generation": generation(R),
            "quartet_features": quartet_features(R, stim, report)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=CFG["model"])
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--tasks", nargs="+", default=list(CFG["tasks"]))
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()
    tag = run_tag(a.model, a.shots)
    res = {t: analyze(a.out, t, tag) for t in a.tasks}
    path = Path(a.out) / f"hw3{suffix(tag)}.json"
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    f = lambda d: f"{100 * d['est']:+.2f} [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}] p={d['p']:.4f}"
    for t, r in res.items():
        for name, q in r["quartet_inference"].items():
            x = q["attitude_R_minus_P"]
            print(f"{t} {name} R-P | items only {f(x['items_only'])} | t over quartets {f(x['t_over_quartet_means'])}"
                  f" | items+quartets {f(x['items_and_quartets'])}")
        e = r["equivalence"]["interaction_D"]
        print(f"{t} D smallest margin: 95% CI {100 * e['smallest_margin_ci95']:.2f}%p, 90% CI {100 * e['smallest_margin_ci90']:.2f}%p")
        fb = r["flip_baselines"]
        print(f"{t} flips P->R {100 * fb['P_to_R_same_quartet']['pooled']['est']:.1f}% | P->P' "
              f"{100 * fb['P_to_P_other_quartet']['pooled']['est']:.1f}% | R->R' {100 * fb['R_to_R_other_quartet']['pooled']['est']:.1f}%"
              f" | diff {f(fb['contrasts']['PR_same_minus_PP_other'])}")
    print("wrote", path)
