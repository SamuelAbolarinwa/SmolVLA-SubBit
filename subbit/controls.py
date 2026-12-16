"""Matched-layer numerical controls. Weights are dequantised before replay."""
import torch


@torch.no_grad()
def fake_integer(w,bits,group=64):
    if bits not in [4,8] or w.ndim!=2 or w.shape[1]%group:
        raise ValueError("Expected 4 or 8 bits and complete groups")
    limit=(1<<(bits-1))-1
    flat=w.float().reshape(-1,group)
    scale=(flat.abs().amax(1,keepdim=True)/limit).clamp_min(1e-9)
    return (torch.round(flat/scale).clamp(-limit,limit)*scale).view_as(w)


def active_rows(item,x):
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK
    # Two image streams, a right-padded instruction, then a single state token.
    text=item['batch'][OBS_LANGUAGE_ATTENTION_MASK].reshape(-1).bool()
    if x.shape[0]!=128+text.numel()+1:
        raise ValueError("Unexpected prefix length")
    keep=torch.ones(x.shape[0],dtype=torch.bool)
    keep[128:-1]=text
    return x[keep]
