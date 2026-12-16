"""Supplementary model added after the original screening returned no eligible model."""
from pathlib import Path
import json,io,zipfile,base64
root=Path(__file__).resolve().parents[1]
nb=json.loads((root/'notebooks/primary_run.ipynb').read_text())
c=nb['cells'][:5]
for i,v in enumerate(c):
    v['metadata']={}
    if i: v.update(outputs=[],execution_count=None)
def src(i,body):
    c[i]['source']=body.strip().splitlines(True)
b=io.BytesIO()
with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED,9) as z:
    for glob in ['kspeech/*.py','config.json','data/*.jsonl','stimuli/*.json','requirements.txt']:
        for p in sorted(root.glob(glob)): z.write(p,p.relative_to(root).as_posix())
src(0,'# HW3 · Supplementary comparison\nOriginal candidates failed NLI gates or required access. Use one additional checkpoint, Qwen3-1.7B with thinking disabled. Apply the original pilot thresholds before the main comparison.')
src(1,''.join(c[1]['source']).replace('/content/hw3_revision','/content/hw3_supplement'))
src(2,"payload='"+base64.b64encode(b.getvalue()).decode()+"'\n"+''.join(c[2]['source'][1:]))
src(3,"""
candidate=next(iter(cfg['supplementary']))
tag=candidate.split('/')[-1]
invoke('run','--phase pilot --model '+candidate)
invoke('analyze','--phase pilot --model '+candidate)
gates=json.loads((out/('summary_pilot_'+tag+'.json')).read_text())['gates']
print(gates)
winner=all(g['extraction_pass'] and g['neutral_pass'] for g in gates.values())
print('ELIGIBLE',winner)
export('pilot','*pilot*')
""")
src(4,"""
if winner:
    invoke('run','--phase main --model '+candidate)
    export('comparison','*main*'+tag+'.jsonl')
else:
    print('Failed gates. No main run.')
""")
nb['cells']=c
for v in c[1:]:compile(''.join(v['source']),'<cell>','exec')
(root/'notebooks/extra_run.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1))
