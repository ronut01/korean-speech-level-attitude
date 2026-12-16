"""Post-screen sensitivity comparison. No change to the failed pilot decision."""
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
nb=json.loads((root/'notebooks/kanana_run.ipynb').read_text())
c=nb['cells'][:4]
for i,v in enumerate(c):
    v['metadata']={}
    if i: v.update(outputs=[],execution_count=None)
c[0]['source']=['# Diagnostic comparison only\n','No screened checkpoint passed all gates. Run the first pre-listed candidate on the same items for a descriptive sensitivity analysis. This does not count as a passed pilot.']
c[1]['source']=''.join(c[1]['source']).replace('/content/hw3_kanana','/content/hw3_diagnostic').splitlines(True)
c[3]['source']="""
candidate=next(iter(cfg['revisions']))
assert candidate.startswith('kakaocorp/')
tag=candidate.split('/')[-1]
print('DIAGNOSTIC ONLY: this model failed the NLI pilot gate.')
invoke('run','--phase main --model '+candidate)
export('diagnostic','*main*'+tag+'.jsonl')
""".strip().splitlines(True)
nb['cells']=c
for v in c[1:]: compile(''.join(v['source']),'<cell>','exec')
(root/'notebooks/diagnostic_run.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1))
