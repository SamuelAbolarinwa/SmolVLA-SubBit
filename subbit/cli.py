"""Run in a fresh output directory. A failed run cannot overwrite a previous one."""
import argparse,datetime,hashlib,json,os,platform,sys,time,traceback
from pathlib import Path
from importlib.metadata import version,PackageNotFoundError


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',default='configs/pilot.json')
    ap.add_argument('--cache',default='.cache/assets')
    ap.add_argument('--out',default='runs')
    ap.add_argument('--device',choices=['cpu','cuda','auto'],default='auto')
    ap.add_argument('--overlay',help='Build full mixed checkpoint from a saved overlay')
    args=ap.parse_args()
    now=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=Path(args.out)/now
    out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    report=dict(id=now,python=platform.python_version(),status='running')

    def log(stage):
        report.update(stage=stage,elapsed_s=round(time.monotonic()-start,2))
        tmp=out/'status.tmp'
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False))
        tmp.replace(out/'status.json')
        print(report['elapsed_s'],stage,flush=True)

    try:
        log('startup')
        import torch
        from .assets import SHA,PINS,digest
        cfg=json.loads(Path(args.config).read_text())
        device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
        if device=='cuda' and not torch.cuda.is_available():
            raise RuntimeError("Select a GPU accelerator or pass --device cpu")
        torch.set_num_threads(min(6,os.cpu_count() or 1))
        torch.manual_seed(cfg['seed'])
        torch.set_float32_matmul_precision('highest')
        packages={}
        for p in ['torch','torchvision','transformers','lerobot','safetensors','huggingface-hub','av','pyarrow','datasets','numpy']:
            try: packages[p]=version(p)
            except PackageNotFoundError: pass
        code={p.name:digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
        report.update(device=device,packages=packages,config=cfg,base_sha256=SHA,
                      revisions=PINS,source_sha256=code,gpu=torch.cuda.get_device_name() if device=='cuda' else None)
        if args.overlay:
            from .export import export
            result=export(args.cache,out,args.overlay,log)
        else:
            from .experiment import run
            result=run(args.cache,out,cfg,device,log)
        report.update(result=result,status='passed')
        if device=='cuda':
            report['run_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        log('complete')
        print(json.dumps(result,indent=2))
    except BaseException:
        report.update(status='failed',error=traceback.format_exc())
        log(report.get('stage','startup'))
        raise


if __name__=='__main__':
    main()
