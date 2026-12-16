"""Paired shot differences and exploratory agreement with exemplar answer positions."""
from collections import Counter
import json
from .common import CFG, ROOT, run_tag, load_extension, load_stimuli
from .data import load_items
from .prompts import shots_for, options
from .hw3 import Rows, boot

def compute():
    samples=load_items('nli','main')
    items={r['guid']:r for r in samples}
    ex=load_items('nli','fewshot')
    stim=load_extension(load_stimuli())
    z,o=[Rows(ROOT/'results','nli',run_tag(CFG['model'],k),stim) for k in (0,1)]
    out={}
    for setting,a in [('zero',z),('one',o)]:
        results={}
        for k in 'NPR':
            matched=Counter()
            letters=Counter()
            pairs=Counter()
            by_label={str(c):Counter() for c in range(3)}
            for r in a.score:
                if r['att']!=k: continue
                item=items[r['guid']]
                examples=shots_for(item,ex)
                assert sorted(e['label'] for e in examples)==[0,1,2]
                assert all(options(e)==options(item) for e in examples)
                correct=[e['label'] for e in examples]
                index=correct.index(r['pred'])
                matched[index+1]+=1
                by_label[str(correct[1])]['total']+=1
                by_label[str(correct[1])]['matched']+=int(index==1)
                letters[r['pred_letter']]+=1
                pairs[str((correct[1],item['rot']))]+=1
            results[k]=dict(exemplar_position=matched,letters=letters,middle_by_gold_example=by_label,
                            middle_class_and_rotation=pairs,n=sum(letters.values()))
        out[setting]=results
    out['paired_change_in_R_minus_P']={}
    for key,variable in [('acc','correct'),('entailment',0),('neutral',1),('contradiction',2)]:
        change=(o.cond('R',variable)-o.cond('P',variable))-(z.cond('R',variable)-z.cond('P',variable))
        out['paired_change_in_R_minus_P'][key]=boot(change,o.lab)
    return out

if __name__=='__main__':
    out=compute()
    print(out['one']['N'])
    (ROOT/'results/demonstrations.json').write_text(json.dumps(out,indent=1)+'\n')
