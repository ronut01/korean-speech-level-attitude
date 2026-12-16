"""Rebuild the isolated transformers 4.x compatibility check for the pinned Kanana model."""
import base64,io,zipfile,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
nb=json.loads((root/'notebooks/primary_run.ipynb').read_text())
c=nb['cells'][:6]
for i,v in enumerate(c):
    v['metadata']={}
    if i: v.update(outputs=[],execution_count=None)
def src(i,body):
    c[i]['source']=body.strip().splitlines(True)
src(0,"# HW3 · Kanana compatibility run\nThe checkpoint defines head_dim=128 separately from hidden_size. Keep the checkpoint unchanged. Use an isolated Transformers 4.x installation for this model only.")
src(1,''.join(c[1]['source']).replace('/content/hw3_revision','/content/hw3_kanana').replace("env=dict(os.environ,", "env=dict(os.environ,PYTHONPATH=str(root/'compat'),"))
src(2,''.join(c[2]['source'][:3])+"""
# Installed only under this notebook's folder, without changing the Qwen environment.
subprocess.run([sys.executable,'-m','pip','install','-q','--target',str(root/'compat'),'--no-deps',
                'transformers==4.52.4','huggingface-hub==0.34.4','tokenizers==0.21.4'],check=True)
print('READY',round(torch.cuda.mem_get_info()[0]/2**30,2),'GiB free')
""")
src(3,"""
candidate=next(iter(cfg['revisions']))
assert candidate.startswith('kakaocorp/')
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
nb['cells']=c[:5]
for v in nb['cells'][1:]:compile(''.join(v['source']),'<cell>','exec')
(root/'notebooks/kanana_run.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1))
