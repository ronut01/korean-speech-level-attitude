"""Generate LaTeX table bodies for the revised paper directly from kspeech.hw3 summaries."""
from pathlib import Path
import json
from .common import CFG, ROOT, run_tag

OUT=ROOT/'results'
TABLES=OUT/'revision_tables'

def load(name):
    return json.loads((OUT/name).read_text())

def write(name, lines):
    TABLES.mkdir(exist_ok=True)
    text='\n'.join(r'\midrule' if row is None else ' & '.join(row)+r' \\' for row in lines)
    (TABLES/(name+'.tex')).write_text(text+'\n')

def pct(x):
    return f'{x*100:.2f}'

def delta(x):
    return f'${x*100:+.2f}$'

def interval(v):
    return f"${100*v['est']:+.2f}\\;[{100*v['lo']:+.2f},{100*v['hi']:+.2f}]$"

def feature_table(base):
    rows=base['nli']['quartet_features']['rows']
    if len(rows)!=10: return
    yn=base['ynat']['quartet_features']['rows']
    kinds=dict(A='Dir.',B='Dis.',C='Imp.',D='Cyn.')
    lines=[]
    for q,v in sorted(rows.items()):
        if q=='Q05': lines.append(None)
        lines.append([q,kinds[v['type']],f"${v['token_diff_R_minus_P']:+.1f}$",
                      'Yes' if v['negation_marker'] else 'No',f"{v['rated_rudeness_R']:.2f}",
                      f"{v['rated_negative_affect_R']:.2f}",str(v['sarcasm_flags_max']),str(v['competence_flags_max']),
                      delta(yn[q]['effect_accuracy']),delta(v['effect_accuracy']),
                      delta(v['effect_share_함의']),delta(v['effect_share_모순'])])
    write('features',lines)

def control_table(base):
    r=base['nli']['conditions']
    if 'X' not in r['families']:return
    def control_row(k,v):
        return [k,pct(v['accuracy']),pct(v['share_함의']),pct(v['share_중립']),pct(v['share_모순'])]
    lines=[control_row(k,r['pooled'][k]) for k in 'NPRX']
    lines.append(None)
    lines += [control_row(k,v) for k,v in sorted(r['by_phrase']['X'].items())]
    write('controls',lines)

def comparison_table(base,other):
    lines=[]
    for task in ('ynat','nli'):
        for label,run in [('Qwen2.5',base),('Kanana',other)]:
            s=run[task]
            q=s['quartet_inference']['selected4']
            change=s['conditions']['contrasts']['R_minus_P']
            lines.append([task.upper(),label,interval(q['interaction_D']['items_only']),
                          interval(q['attitude_R_minus_P']['items_only']),
                          interval(change['share_모순']) if task=='nli' else '---'])
    write('models',lines)

def shot_table(base,few):
    lines=[]
    for n,run in enumerate([base,few]):
        r=run['nli']['conditions']
        if n:lines.append(None)
        for k in 'NPR':
            v=r['pooled'][k]
            lines.append([str(n),k,pct(v['accuracy']),pct(v['share_함의']),pct(v['share_중립']),
                          pct(v['share_모순']),pct(r['recall'][k]['중립'])])
    write('shots',lines)

if __name__=='__main__':
    base=load('hw3.json')
    control_table(base)
    feature_table(base)
    for model in [*CFG['revisions'], *CFG['supplementary']]:
        name='hw3_'+run_tag(model)+'.json'
        if (OUT/name).exists():
            comparison_table(base,load(name))
            break
    name='hw3_'+run_tag(CFG['model'],1)+'.json'
    if (OUT/name).exists():shot_table(base,load(name))
    print('Generated',sorted(f.name for f in TABLES.glob('*.tex')))
