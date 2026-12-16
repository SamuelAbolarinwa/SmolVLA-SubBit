"""Generate readable, self-contained Kaggle notebooks from the reviewed source tree."""
from pathlib import Path
import json,hashlib
import nbformat as nb
ROOT=Path(__file__).resolve().parents[1]
N=nb.v4

start="""from pathlib import Path
import datetime, sys, os, json, subprocess, shutil, tempfile, traceback, zipfile
TAG = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
TEMP = Path('/kaggle/temp') if Path('/kaggle').exists() else Path(tempfile.gettempdir())
TEMP.mkdir(exist_ok=True, parents=True)
WORK = Path('/kaggle/working') if Path('/kaggle').exists() else Path.cwd()
ROOT = Path(tempfile.mkdtemp(prefix='subbit-',dir=TEMP))
RUN = WORK / ('subbit-' + PROFILE + '-' + TAG)
RUN.mkdir(parents=True)
CACHE = TEMP / 'subbit-pinned-v1'
ENV = dict(os.environ, HF_HUB_DISABLE_XET='1', HF_HUB_DISABLE_TELEMETRY='1',
           HF_HUB_DOWNLOAD_TIMEOUT='180', TOKENIZERS_PARALLELISM='false',
           USE_TF='0', USE_FLAX='0', PYTHONUNBUFFERED='1')
ENV.pop('PYTHONPATH',None)
print(PROFILE, RUN)"""

run="""def execute(command):
    with open(RUN/'run.log','a') as log:
        p = subprocess.Popen([str(x) for x in command], cwd=ROOT, env=ENV,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            log.write(line)
            log.flush()
            if '%' not in line:
                print(line.rstrip(),flush=True)
        if p.wait():
            raise RuntimeError(f'Step failed with exit code {p.returncode}, see run.log')

def status(state,stage,error=None):
    (RUN/'notebook.json').write_text(json.dumps(dict(id=TAG,profile=PROFILE,
        status=state,stage=stage,error=error),indent=2))
    print(state.upper(),stage)

stage='setup'
status('running',stage)
try:
    # Keep Kaggle's CUDA build. Use a separate Python process for every stage.
    execute([sys.executable,'-m','venv','--system-site-packages',ROOT/'env'])
    py=ROOT/'env/bin/python'
    pip=[py,'-m','pip','install','--disable-pip-version-check','--no-input','-q']
    execute([py,'-c', "import torch,torchvision; print(torch.__version__,torchvision.__version__); assert torch.cuda.is_available(), 'Choose a GPU under Settings'"])
    execute(pip+['--no-deps','lerobot==0.4.4'])
    execute(pip+['-r','requirements.txt'])
    stage='train and compare'
    status('running',stage)
    base=[py,'-m','subbit.cli','--cache',CACHE,'--device','cuda','--config','configs/'+PROFILE+'.json']
    execute(base+['--out',RUN/'training'])
    receipt,=(RUN/'training').glob('*/status.json')
    report=json.loads(receipt.read_text())
    assert report['status']=='passed'
    if EXPORT_MIXED:
        stage='mixed checkpoint'
        status('running',stage)
        execute(base+['--out',RUN/'export','--overlay',receipt.parent/'recovered.safetensors'])
    status('passed','complete')
except Exception:
    status('failed',stage,traceback.format_exc())
    traceback.print_exc()
finally:
    # Preserve diagnostics even when the environment or model fails.
    archive = WORK / (RUN.name+'-report.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in RUN.rglob('*'):
            if f.is_file() and (f.suffix=='.json' or f.name in ['run.log','predictions.safetensors']):
                z.write(f,f.relative_to(RUN))
    print('Report for review:',archive)"""

end="""info=json.loads((RUN/'notebook.json').read_text())
print('EXPERIMENT',info['status'].upper(), '•',info['stage'])
if info['status']=='passed':
    result=report['result']
    print('Target BPW', result['target_bpw'])
    print('Condition             RMSE 10    RMSE 50    Gripper disagreements')
    for name,m in result['metrics'].items():
        print(f"{name:21s} {m['rmse_first10']:8.4f}  {m['rmse_all50']:8.4f}    {m['grip_flips_first10']}/{m['grip_total']}")
    if EXPORT_MIXED:
        file,=(RUN/'export').glob('*/mixed.safetensors')
        print('Complete mixed file (MB)',file.stat().st_size/1e6)
else:
    print('The experiment failed. The notebook can finish so the diagnostic ZIP is saved.')
    print(info['error'])
print('Send the report ZIP only. Retain all model files in the saved version.')"""

profiles={
 'pilot':('01_Pilot','Reproduce the first four-projection experiment. This checks the Kaggle environment.'),
 'compare':('02_Compare','Test 15 projections with simulated INT8 and INT4 controls on the same observations.'),
 'object':('03_Object','Run the next experiment across all ten LIBERO-Object instructions. Each has separate calibration and diagnostic episodes.')}
for profile,(filename,goal) in profiles.items():
    cells=[N.new_markdown_cell(f"""# SmolVLA Subbit • {filename.replace('_',' ')}
{goal}

**Settings** • GPU T4 or better, Internet on, no attached datasets, Save Version → Save & Run All.
Only one GPU is used. A normal completion saves a packed weight update, measurements and a small report ZIP. Read **EXPERIMENT PASSED / FAILED** in the last cell. Offline comparisons do not measure task success.
"""),N.new_code_cell(f"PROFILE = {profile!r}\nEXPORT_MIXED = True\n"+start),
    N.new_markdown_cell("## Frozen experiment settings\nThe original model and data revisions are pinned. The following cells recreate the repository in temporary storage. No GitHub account or secret is needed.")]
    for path in [ROOT/'configs'/f'{profile}.json',ROOT/'requirements.txt',*sorted((ROOT/'subbit').glob('*.py'))]:
        name=str(path.relative_to(ROOT))
        source=path.read_text()
        if "'''" in source: raise ValueError(name)
        code=f"dest = ROOT / {name!r}\ndest.parent.mkdir(parents=True,exist_ok=True)\n_ = dest.write_text(r'''{source}''')"
        cells.append(N.new_code_cell(code,metadata={'jupyter':{'source_hidden':True}}))
    cells += [N.new_markdown_cell("## Install, train and validate\nFit each projection against the unmodified teacher, reload the packed signs, then replay the same observations with the same flow noise."),N.new_code_cell(run),
        N.new_markdown_cell("## Results\nLower RMSE means closer agreement with the teacher. Inspect the gripper separately."),N.new_code_cell(end)]
    for i,c in enumerate(cells):
        c.id=hashlib.sha256((str(i)+c.source).encode()).hexdigest()[:12]
        if c.cell_type=='code':compile(c.source,filename,'exec')
    book=N.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    nb.validate(book)
    nb.write(book,ROOT/'notebooks'/f'{filename}.ipynb')
