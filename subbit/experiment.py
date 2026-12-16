"""Independent layer recovery followed by paired full-policy replay."""
import json
from pathlib import Path
import time
import torch
from safetensors.torch import save_file, load_file
from .binary import BinaryLinear, initialise, fit
from .policy import prepare, predict
from .assets import SHA, digest
from .controls import fake_integer, active_rows

PREFIX = 'model.vlm_with_expert.vlm.model.text_model.layers.'


def targets(cfg):
    if not set(cfg['projections']) <= {'up_proj','gate_proj','down_proj'}:
        raise ValueError("Only language MLPs are in scope")
    if not all(0 <= i < 15 for i in cfg['layers']):
        raise ValueError("Select layers 0-14. The last MLP is downstream of the final prefix cache.")
    names = [f'{PREFIX}{i}.mlp.{k}' for i in cfg['layers'] for k in cfg['projections']]
    if not names or len(names)!=len(set(names)):
        raise ValueError("Need unique non-empty selection")
    return names


def bytes_of(state):
    return sum(t.element_size()*t.numel() for t in state.values())


def write_overlay(out,name,states):
    flat = {key+'.'+k:v for key,s in states.items() for k,v in s.items()}
    path = out/(name+'.safetensors')
    save_file(flat,str(path),metadata={'base_sha256':SHA,'format':'subbit-v1'})
    return path


def read_overlay(path):
    from safetensors import safe_open
    with safe_open(str(path),framework='pt') as f:
        meta=f.metadata() or {}
        if meta.get('base_sha256')!=SHA or meta.get('format')!='subbit-v1':
            raise ValueError("Overlay has the wrong base model or format")
    groups = {}
    for key,v in load_file(path).items():
        k,part = key.rsplit('.',1)
        groups.setdefault(k,{})[part]=v
    return groups


def install(policy,states,device):
    for path,s in states.items():
        if not path.startswith(PREFIX) or not path.endswith(('.down_proj','.up_proj','.gate_proj')):
            raise ValueError("Unexpected layer")
        parent,attr = path.rsplit('.',1)
        module = policy.get_submodule(parent)
        old = getattr(module,attr)
        shape = (old.row.numel(),old.col.numel()) if isinstance(old,BinaryLinear) else old.weight.shape
        layer = BinaryLinear.restore(s,device)
        if (len(layer.row),len(layer.col))!=tuple(shape):
            raise ValueError("Shape mismatch")
        setattr(module,attr,layer.eval())


def score(pred,ref,samples,stats):
    diff = pred-ref
    raw = pred*stats['action.std'] + stats['action.mean']
    raw_ref = ref*stats['action.std'] + stats['action.mean']
    gt = torch.stack([x['gt'] for x in samples])
    flips = (raw[:,:10,6]>=0)!=(raw_ref[:,:10,6]>=0)
    return dict(rmse_first10=diff[:,:10].square().mean().sqrt().item(),
                rmse_all50=diff.square().mean().sqrt().item(),
                grip_flips_first10=int(flips.sum()), grip_total=flips.numel(),
                demo_mae_first10=(raw[:,:10]-gt).abs().mean().item(),
                per_sample_rmse10=diff[:,:10].square().mean((1,2)).sqrt().tolist())


def run(root,out,cfg,device,log):
    names = targets(cfg)
    log('prepare')
    policy,data,stats = prepare(root,cfg,device)
    cal = [x for x in data if x['split']=='calibration']
    probe = [x for x in data if x['split']=='probe']
    table = [{k:x[k] for k in ('ep','frame','task','instruction','split')} for x in data]
    (out/'samples.json').write_text(json.dumps(table,indent=2))
    captures = {k:[] for k in names}

    def hook(key):
        def record(module,args,y):
            captures[key].append(args[0].detach().reshape(-1,args[0].shape[-1]).cpu())
        return record

    log('collect teacher activations')
    handles = [policy.get_submodule(k).register_forward_hook(hook(k)) for k in names]
    try:
        for x in cal:
            predict(policy,x,device)
    finally:
        for h in handles:
            h.remove()
    if any(len(v)!=len(cal) for v in captures.values()):
        raise ValueError("Unexpected number of language MLP calls")
    log('reference predictions')
    ref = torch.stack([predict(policy,x,device) for x in probe])
    base = score(ref,ref,probe,stats)
    initial,trained,records = {},{},{}
    for idx,key in enumerate(names):
        log('recover '+key)
        torch.manual_seed(cfg['seed']+idx)
        module = policy.get_submodule(key)
        if not isinstance(module,torch.nn.Linear) or module.bias is not None:
            raise ValueError("Expected bias-free linear projection")
        rows = captures.pop(key)
        if cfg.get('exclude_padding'):
            rows = [active_rows(item,t) for item,t in zip(cal,rows,strict=True)]
        x = torch.cat(rows).to(device)
        y = module(x)
        layer = initialise(module.weight, cfg['bpw'], cfg['rotations'])
        initial[key] = layer.pack_state()
        def relative(state):
            approx = BinaryLinear.restore(state,device)(x)
            return ((approx-y).norm()/y.norm().clamp_min(1e-10)).item()
        trace = fit(layer,x,y,cfg['steps'],cfg['seed']+idx)
        trained[key] = layer.pack_state()
        bits = bytes_of(trained[key])*8/module.weight.numel()
        if bits > cfg['bpw']:
            raise ValueError('Over budget')
        records[key] = dict(rank=layer.latent.numel(),bpw=bits,weights=module.weight.numel(),
            calibration_rows=len(x),relative_before=relative(initial[key]),
            relative_after=relative(trained[key]),loss_trace=trace)
        (out/'layers.json').write_text(json.dumps(records,indent=2))
        write_overlay(out,'partial',trained)
    metrics = {'reference':base}
    chunks = {'reference':ref,'ground_truth_first10':torch.stack([x['gt'] for x in probe])}
    if cfg.get('integer_controls'):
        modules = [policy.get_submodule(k) for k in names]
        saved = [m.weight.detach().cpu().clone() for m in modules]
        for bits in [8,4]:
            label = f'simulated_int{bits}'
            log('replay '+label)
            for m,w in zip(modules,saved,strict=True):
                m.weight.copy_(fake_integer(w,bits))
            chunks[label] = torch.stack([predict(policy,x,device) for x in probe])
            metrics[label] = score(chunks[label],ref,probe,stats)
        for m,w in zip(modules,saved,strict=True):
            m.weight.copy_(w)
        del modules, saved
    for label,states in [('initial',initial),('recovered',trained)]:
        log('reload and evaluate '+label)
        path = write_overlay(out,label,states)
        loaded = read_overlay(path)
        if set(loaded)!=set(names):
            raise ValueError("Incomplete saved overlay")
        install(policy,loaded,device)
        pred = torch.stack([predict(policy,x,device) for x in probe])
        chunks[label] = pred
        metrics[label] = score(pred,ref,probe,stats)
    (out/'partial.safetensors').unlink(missing_ok=True)
    save_file(chunks,str(out/'predictions.safetensors'))
    size = sum(bytes_of(s) for s in trained.values())
    count = sum(r['weights'] for r in records.values())
    return dict(metrics=metrics, target_parameters=count, tensor_payload_bytes=size,
                target_bpw=8*size/count, overlay_file_bytes=path.stat().st_size,
                overlay_sha256=digest(path),probe_observations=len(probe),
                calibration_observations=len(cal))
