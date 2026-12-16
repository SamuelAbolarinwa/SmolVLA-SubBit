import torch
import pytest
from safetensors.torch import save_file
from subbit.binary import (budget_rank, nbytes, pack, unpack, sign, initialise,
                           BinaryLinear, fit)
from subbit.experiment import (targets, bytes_of, score, read_overlay,
                               write_overlay, install, PREFIX)
from subbit.observations import collect


def test_sign_round_trip_padding():
    x = torch.tensor([[0.,1.,-2.],[-.1,3.,0.]])
    assert pack(x).tolist()==[51]
    assert torch.equal(unpack(pack(x),x.shape),sign(x))
    with pytest.raises(ValueError):
        unpack(pack(x),(3,4))


@pytest.mark.parametrize("m,n,b",[(960,2560,.75),(2560,960,.25),(321,719,.5)])
def test_budget_is_maximal(m,n,b):
    r=budget_rank(m,n,b)
    assert 8*nbytes(m,n,r)<=b*m*n<8*nbytes(m,n,r+1)


def test_no_silent_budget_overrun():
    for budget in (0,1,.1):
        with pytest.raises(ValueError):
            budget_rank(8,8,budget)


def test_train_store_and_reload(tmp_path):
    torch.manual_seed(2)
    w = torch.randn(112,160)
    layer = initialise(w,.8,2)
    x = torch.randn(30,160)
    before = layer.row.detach().clone()
    fit(layer,x,x@w.T,4,73)
    assert not torch.equal(before,layer.row)
    state = layer.pack_state()
    assert bytes_of(state)==nbytes(*w.shape,len(layer.latent))
    path = write_overlay(tmp_path,'test',{'test':state})
    reload = BinaryLinear.restore(read_overlay(path)['test'])
    weight = reload.row[:,None]*((reload.a*reload.latent)@reload.b)*reload.col
    torch.testing.assert_close(reload(x),x@weight.T,atol=1e-4,rtol=1e-4)
    assert len(list(reload.parameters()))==0
    save_file(state,str(tmp_path/'bad.safetensors'))
    with pytest.raises(ValueError):
        read_overlay(tmp_path/'bad.safetensors')


def test_protected_and_terminal_layers():
    for cfg in [dict(layers=[15],projections=['down_proj']),dict(layers=[0],projections=['lm_expert'])]:
        with pytest.raises(ValueError):
            targets(cfg)
    with pytest.raises(ValueError):
        install(torch.nn.Identity(),{'model.vlm_with_expert.lm_expert':{}},'cpu')


def test_split_rejects_overlap(tmp_path):
    with pytest.raises(ValueError):
        collect(tmp_path,dict(calibration=[1],probe=[1]))


def test_two_horizons():
    pred = torch.ones(2,50,7)
    ref = pred.clone()
    pred[:,10:,:]=0
    s=score(pred,ref,[dict(gt=torch.ones(10,7))]*2,
            {'action.std':torch.ones(7),'action.mean':torch.zeros(7)})
    assert s['rmse_first10']==s['demo_mae_first10']==0
    assert s['rmse_all50']>0


def test_controls():
    from subbit.controls import fake_integer
    x = torch.cat([torch.zeros(1,64), torch.linspace(-1,1,64)[None]],1)
    q=fake_integer(x,4)
    assert q.unique().numel()<=15 and q[0,0]==0 and q.isfinite().all()
    assert (fake_integer(x,8)-x).norm() < (q-x).norm()


def test_mixed_export(tmp_path,monkeypatch):
    from subbit import export
    from torch import nn
    p=nn.Module()
    key=PREFIX+'2.mlp.down_proj'
    node=p
    for part in key.split('.')[:-1]:
        node.add_module(part,nn.Module())
        node=getattr(node,part)
    node.down_proj=nn.Linear(128,96,bias=False)
    p.other=nn.Linear(2,4)
    source=tmp_path/'original.safetensors'
    save_file(p.state_dict(),str(source))
    monkeypatch.setattr(export,'checkpoint',lambda root:source)
    layer=initialise(node.down_proj.weight,.75)
    path=write_overlay(tmp_path,'overlay',{key:layer.pack_state()})
    stats=export.export(tmp_path,tmp_path,path,lambda s:None)
    assert stats['file_bytes']<stats['input_bytes']
    export.load_mixed(p,tmp_path/'mixed.safetensors','cpu')
    x=torch.randn(1,128)
    torch.testing.assert_close(node.down_proj(x), BinaryLinear.restore(layer.pack_state())(x))
