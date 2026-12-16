"""Binary low-rank linear layer. All on-disk signs are physically bit-packed."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def nbytes(m, n, r):
    # Both streams are padded independently. Magnitudes are stored as FP16.
    return (m*r+7)//8 + (n*r+7)//8 + 2*(m+n+r)


def budget_rank(m, n, bpw):
    if not (0 < bpw < 1):
        raise ValueError("Expected a sub-one-bit budget")
    r = min(m, n, int((bpw*m*n-16*(m+n))//(m+n+16)))
    while r > 0 and 8*nbytes(m, n, r) > bpw*m*n:
        r -= 1
    if r < 1:
        raise ValueError("No feasible rank with FP16 scales")
    return r


def pack(t):
    bits = np.packbits((t.detach().cpu().numpy() >= 0).reshape(-1), bitorder="little")
    return torch.from_numpy(bits)


def unpack(bits, shape, device='cpu'):
    count = int(np.prod(shape))
    if bits.dtype != torch.uint8 or bits.numel() != (count+7)//8:
        raise ValueError("Wrong packed length or dtype")
    v = np.unpackbits(bits.cpu().numpy(), count=count, bitorder='little')
    return torch.from_numpy(v.reshape(shape)).to(device=device, dtype=torch.float32)*2-1


def sign(x):
    return (x >= 0).to(x.dtype)*2-1


def ste(x):
    # Hard signs on the forward pass, clipped straight-through gradient.
    soft = x.clamp(-1.5, 1.5)
    return soft + (sign(x) - soft).detach()


class BinaryLinear(nn.Module):
    """Trainable or inference-only. Only pack_state() is a compressed format."""
    def __init__(self, a, b, row, col, latent, trainable=True):
        super().__init__()
        self.trainable = trainable
        for k,v in dict(a=a,b=b,row=row,col=col,latent=latent).items():
            if trainable:
                self.register_parameter(k, nn.Parameter(v.detach().clone()))
            else:
                self.register_buffer(k, v)

    def forward(self, x):
        a,b = (ste(self.a),ste(self.b)) if self.trainable else (self.a,self.b)
        z = F.linear(x*self.col, b)
        return F.linear(z*self.latent, a)*self.row

    @torch.no_grad()
    def pack_state(self):
        d = {"left":pack(self.a), "right":pack(self.b)}
        for k in ("row","col","latent"):
            v = getattr(self,k).detach().cpu().half().contiguous()
            if not torch.isfinite(v).all():
                raise ValueError("Non-finite scale")
            d[k] = v
        return d

    @classmethod
    def restore(cls, state, device='cpu'):
        row,col,lat = [state[k].float().to(device) for k in ("row","col","latent")]
        a = unpack(state["left"], (row.numel(),lat.numel()),device)
        b = unpack(state["right"], (lat.numel(),col.numel()),device)
        return cls(a,b,row,col,lat,False)


@torch.no_grad()
def initialise(w, budget, rotations=3):
    """Randomised SVD, joint orthogonal alignment, norm scales, global projection."""
    w = w.float()
    m,n = w.shape
    r = budget_rank(m,n,budget)
    u,s,v = torch.svd_lowrank(w,q=min(m,n,r+16),niter=2)
    root = s[:r].sqrt()
    a,b = u[:,:r]*root, v[:,:r]*root
    # A single shared rotation preserves the full-precision product a @ b.T.
    z = torch.cat((a,b))
    for _ in range(rotations):
        left,_,right = torch.linalg.svd(z.T @ sign(z),full_matrices=False)
        z = z @ (left @ right)
    a,b = z[:m],z[m:].T
    row = a.square().mean(1).sqrt().clamp_min(1e-8)
    col = b.square().mean(0).sqrt().clamp_min(1e-8)
    a,b = a/row[:,None],b/col
    raw = (sign(a) @ sign(b))*row[:,None]*col
    scale = (w*raw).sum()/raw.square().sum().clamp_min(1e-12)
    return BinaryLinear(a,b,row,col,scale.expand(r).clone())


def fit(layer, inputs, targets, steps, seed):
    """Local teacher-output distillation. No diagnostic data or task rewards."""
    gen = torch.Generator(device=inputs.device).manual_seed(seed)
    opt = torch.optim.Adam([
        {'params':[layer.a,layer.b], 'lr':0.003},
        {'params':[layer.row,layer.col], 'lr':0.0004},
        {'params':[layer.latent], 'lr':0.002}])
    scale = targets.square().mean().clamp_min(1e-9)
    trace = []
    for i in range(steps):
        idx = torch.randint(len(inputs),(128,),generator=gen,device=inputs.device)
        pred = layer(inputs[idx])
        loss = F.mse_loss(pred, targets[idx]) / scale
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(layer.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if i in (0,steps-1) or (i+1)%25==0:
            trace.append([i+1,loss.item()])
    return trace
