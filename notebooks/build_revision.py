"""Generate the sequential HW3 Colab notebook. Run from the project root."""
import pathlib, zipfile, json, base64, io
root = pathlib.Path(__file__).resolve().parents[1]
cells=[]
def cell(src,kind="code"):
    c=dict(cell_type=kind,source=src.strip().splitlines(keepends=True),metadata={},id=f"rev-{len(cells)}")
    if kind=="code": c.update(outputs=[],execution_count=None)
    cells.append(c)
archive=io.BytesIO()
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,9) as z:
    for glob in ['kspeech/*.py','config.json','data/*.jsonl','stimuli/*.json','requirements.txt']:
        for p in sorted(root.glob(glob)): z.write(p,p.relative_to(root).as_posix())
cell('# HW3 · KLUE 추가 실험\nColab T4에서 실행합니다. 단계별 출력은 압축된 원본 JSONL입니다. 모델은 저장하지 않습니다. 파일럿 통과 시에만 비교 모델을 실행합니다.', 'markdown')
cell('''
import torch, sys, pathlib, os, base64, io, json, zipfile, subprocess, hashlib
assert torch.cuda.is_available(), "Select a Colab GPU"
print(torch.cuda.get_device_name(0))
root=pathlib.Path('/content/hw3_revision')
out=root/'results'
out.mkdir(exist_ok=True,parents=True)
os.chdir(root)
def invoke(module,args):
    cmd=[sys.executable,'-u','-m','kspeech.'+module,*args.split(),'--out',str(out)]
    print(' '.join(cmd),flush=True)
    env=dict(os.environ,HF_HUB_DISABLE_PROGRESS_BARS='1',TRANSFORMERS_VERBOSITY='error',TOKENIZERS_PARALLELISM='false')
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env) as p:
        tail=[]
        for line in p.stdout:
            tail=(tail+[line])[-20:]
            if line.startswith('[') or 'eta ' in line or 'pass"' in line: print(line.strip(),flush=True)
        if p.wait():
            print(''.join(tail)[-2200:])
            raise RuntimeError('Failed: '+args)
def export(name,pattern):
    b=io.BytesIO()
    files=sorted(out.glob(pattern))
    assert files
    with zipfile.ZipFile(b,'w',zipfile.ZIP_LZMA) as z:
        for f in files: z.write(f,f.name)
    print('HW3_BEGIN',name,hashlib.sha256(b.getvalue()).hexdigest())
    print(base64.b64encode(b.getvalue()).decode())
    print('HW3_END',name,len(files))
''')
cell("payload='"+base64.b64encode(archive.getvalue()).decode()+"'\nzipfile.ZipFile(io.BytesIO(base64.b64decode(payload))).extractall(root)\ncfg=json.loads((root/'config.json').read_text())\nsubprocess.run([sys.executable,'-m','pip','install','-q','-r','requirements.txt'],check=True)\nprint('READY')")
cell('''
# X controls, both tasks including generation
invoke('run','--phase ext --sets x')
export('controls','*ext*1.5B-Instruct.jsonl')
''')
cell('''
# Pilot selection, in the fixed order. No login or license acceptance.
winner=None
for candidate in cfg['revisions']:
    tag=candidate.split('/')[-1]
    try:
        invoke('run','--phase pilot --model '+candidate)
        invoke('analyze','--phase pilot --model '+candidate)
    except RuntimeError as e:
        print('UNAVAILABLE OR INCOMPATIBLE',e)
        continue
    gates=json.loads((out/('summary_pilot_'+tag+'.json')).read_text())['gates']
    print(gates)
    if all(g['extraction_pass'] and g['neutral_pass'] for g in gates.values()):
        winner=candidate
        break
print('PILOT_SELECTION',winner)
if list(out.glob('*pilot*')): export('pilot','*pilot*')
''')
cell('''
# Full comparison on the identical primary items and prompts
if winner:
    invoke('run','--phase main --model '+winner)
    export('comparison','*main*'+winner.split('/')[-1]+'.jsonl')
else:
    print('No eligible model')
''')
cell('''
# One fixed training example per class, NLI
invoke('run','--phase main --part score --tasks nli --shots 1')
export('examples','*main*1shot.jsonl')
''')
cell('''
# Additional quartets, both tasks
invoke('run','--phase ext --sets q')
export('extension','*ext*1.5B-Instruct.jsonl')
''')
nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name="Python 3",language="python",name="python3"),accelerator="GPU"),nbformat=4,nbformat_minor=5)
for c in cells[1:]: compile(''.join(c['source']),'<cell>','exec')
(root/'notebooks'/'primary_run.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1))
