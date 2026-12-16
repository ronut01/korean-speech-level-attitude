"""Verify the full test grid against saved prompts and labels; compute manuscript cross-checks.

Run python -m kspeech.audit_revision from the code directory. No GPU or network needed.
"""
import json
from collections import Counter
from itertools import combinations
import numpy as np
from .common import ROOT, CFG, LABELS, load_stimuli, load_extension, read_jsonl, run_tag
from .run import make_jobs, job_key
from .data import load_items
from .prompts import options, shots_for, user_message
from .parse import parse_generation
from .hw3 import Rows, boot

S = load_extension(load_stimuli())
OUT = ROOT / "results"


def verify(task, phase, part, tag, sets=()):
    rows = read_jsonl(OUT / f"{phase}_{part}_{task}_{tag}.jsonl")
    jobs = make_jobs(task, phase, part, S, sets=sets)
    planned = {job_key(part, it, c): (it, c) for it, c in jobs}
    assert len(rows) == len(planned) == len(set(r["key"] for r in rows)), (task, phase, part, tag, len(rows), len(planned))
    for r in rows:
        it, c = planned[r["key"]]
        assert all(it[k] == r[k] for k in ["guid", "task"])
        assert all(c[k] == r[k] for k in ["ending", "att", "q"])
        assert r["gold"] == it["label"] and r["correct"] == int(r["pred"] == r["gold"])
        assert r["over_limit"] == (r["n_tokens"] > CFG["max_input_tokens"])
        opt = dict(options(it))
        if part == "score":
            assert opt[r["pred_letter"]] == r["pred"]
            assert len(r["probs"]) == len(opt)
            assert r["probs"][list(opt).index(r["pred_letter"])] == max(r["probs"])
        else:
            parsed = parse_generation(r["raw"], list(opt), {k: LABELS[task][v] for k,v in opt.items()})
            assert all(parsed[k] == r[k] for k in parsed) and opt.get(parsed["extracted"]) == r["pred"]
    audit = dict(n=len(rows), max_tokens=max(r["n_tokens"] for r in rows),
                 over_limit=sum(r["over_limit"] for r in rows))
    if part == "score":
        audit["min_mass"] = min(r["cand_mass"] for r in rows)
    else:
        audit["non_strict"] = dict(Counter(r["raw"] for r in rows if not r["strict"]).most_common(10))
        audit["hit_cap"] = sum(r["hit_cap"] for r in rows)
    return audit


def check_sample(task):
    sets=[load_items(task, section) for section in ["main","pilot","fewshot"]]
    for k in ["hash","guid"]:
        assert all({r[k] for r in a}.isdisjoint({r[k] for r in b}) for a,b in combinations(sets,2))
    assert all(v == CFG["tasks"][task]["per_class"] for v in Counter(r["label"] for r in sets[0]).values())
    if task == "nli":
        assert sorted(i["label"] for i in sets[-1]) == [0,1,2]
        for it in sets[0]:
            ex = shots_for(it,sets[-1])
            assert all(options(i)==options(it) for i in ex)
            prompt = user_message(S,dict(ending="Y",att="N",q=None),it,ex)
            assert prompt.count("답: ") == 3 and prompt.count("전제: ") == 4


def main():
    audit = {}
    base = run_tag(CFG["model"])
    for task in LABELS:
        check_sample(task)
        for phase in ["pilot","main","ext"]:
            for part in ["score","gen"]:
                audit[f"{phase}_{part}_{task}_{base}"] = verify(task,phase,part,base,["x","q"])
        a=Rows(OUT,task,base,S)
        assert "passed10" in a.qsets and "X" in a.families
        p=np.mean([a.val("P",q) for q in a.units("P")],0)
        audit[task]={"ending_with_P":boot(p[:,0]-p[:,1],a.lab),
                     "R_minus_X":boot(a.cond("R")-a.cond("X"),a.lab)}
        # Direct pairwise check of the same-attitude flip baseline.
        pp=np.mean([a.pred["P",q]!=a.pred["P",k] for q,k in combinations(a.units("P"),2)],0)
        audit[task]["P_P_flip"] = boot(pp.mean(1),a.lab)
        audit[task]["x_audit"] = dict(n=sum(r["att"]=="X" for r in a.gen),
                                      strict=sum(r["att"]=="X" and r["strict"] for r in a.gen),
                                      extracted=sum(r["att"]=="X" and r["pred"] is not None for r in a.gen))
        item={r["guid"]: r for r in a.items}
        slot=[r for r in a.score if r["att"]=="X" and r["q"] is None]
        assert len(slot)==2*int(a.gen_mask.sum())
        audit[task]["matched_X_rerun_disagreements"] = int(sum(
            r["pred"]!=a.pred["X",S["controls"][item[r["guid"]]["cq"]]["id"]][a.guids.index(r["guid"]), "YB".index(r["ending"])]
            for r in slot))
    tag=run_tag(CFG["model"],1)
    audit["main_score_nli_"+tag]=verify("nli","main","score",tag)
    for model in [*CFG["revisions"], *CFG["supplementary"]]:
        tag=run_tag(model)
        for phase in ["pilot","main"]:
            if not (OUT/f"meta_{phase}_{tag}.jsonl").exists(): continue
            for part in ["score","gen"]:
                for task in LABELS:
                    audit[f"{phase}_{part}_{task}_{tag}"]=verify(task,phase,part,tag)
    path=OUT/"audit_revision.json"
    path.write_text(json.dumps(audit,indent=2,ensure_ascii=False)+"\n")
    print("Verified",sum(v.get("n",0) for v in audit.values()),"rows.",path)


if __name__=="__main__":
    main()
