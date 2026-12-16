"""Consolidate untouched tensors and packed factors without re-encoding the base."""
from safetensors.torch import load_file, save_file
from safetensors import safe_open
from .assets import checkpoint,digest,SHA
from .experiment import read_overlay,install,bytes_of
import torch


def export(root,out,overlay,log):
    log('verify overlay and original tensors')
    base = checkpoint(root)
    state = load_file(base)
    groups = read_overlay(overlay)
    if not groups:
        raise ValueError("Empty overlay")
    original = bytes_of(state)
    for k,g in groups.items():
        old = state.pop(k+'.weight')
        if old.shape != (g['row'].numel(),g['col'].numel()):
            raise ValueError(k)
        for key,v in g.items():
            state['packed.'+k+'.'+key] = v
    log("write mixed checkpoint")
    path = out/'mixed.safetensors'
    save_file(state,str(path),metadata={'base_sha256':SHA,'format':'mixed-v1'})
    log("verify every reloaded tensor")
    with safe_open(str(path),framework='pt') as f:
        if set(f.keys()) != set(state):
            raise ValueError('Key mismatch')
        for k,tensor in state.items():
            if not torch.equal(tensor,f.get_tensor(k)):
                raise ValueError('Round trip failed: '+k)
    return dict(input_bytes=base.stat().st_size, file_bytes=path.stat().st_size,
                original_payload=original, mixed_payload=bytes_of(state),
                reduction_pct=100*(1-path.stat().st_size/base.stat().st_size),
                overlay_sha256=digest(overlay),mixed_sha256=digest(path))


def load_mixed(policy,path,device):
    """Install a mixed-v1 checkpoint into a matching SmolVLAPolicy instance."""
    with safe_open(str(path),framework='pt') as f:
        if f.metadata().get('format')!='mixed-v1' or f.metadata().get('base_sha256')!=SHA:
            raise ValueError("Expected the pinned mixed checkpoint")
    groups,base = {},{}
    for k,v in load_file(path).items():
        if k.startswith('packed.'):
            name,part=k[len('packed.'):].rsplit('.',1)
            groups.setdefault(name,{})[part]=v
        else:
            base[k]=v
    # Verify that *only* the replaced weights are absent.
    result=policy.load_state_dict(base,strict=False)
    if result.unexpected_keys or set(result.missing_keys)!={k+'.weight' for k in groups}:
        raise ValueError(result)
    install(policy,groups,device)
    return policy.float().eval().to(device)
