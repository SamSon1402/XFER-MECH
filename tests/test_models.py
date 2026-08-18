import torch
from xfermech.models import SharedMechanismWorldModel,ScratchWorldModel
from xfermech.data.environment import TRAIN_EMBODIMENTS

def test_shared_forward():
    m=SharedMechanismWorldModel(
        state_dim=9,latent_dim=8,hidden_dim=32,adapter_hidden_dim=16
    )
    s=torch.randn(6,9)
    ra=torch.randn(6,len(TRAIN_EMBODIMENTS),3)
    sn=torch.randn(6,9)
    out=m.paired_forward(s,ra,sn)
    assert out["pred_next_states"].shape==(6,len(TRAIN_EMBODIMENTS),9)
    assert out["latents"].shape==(6,len(TRAIN_EMBODIMENTS),8)
    assert out["loss_total"].ndim==0

def test_transfer_adapter_shape():
    m=SharedMechanismWorldModel(
        state_dim=9,latent_dim=8,hidden_dim=32,adapter_hidden_dim=16
    )
    adapter=m.make_transfer_adapter()
    z=adapter(torch.randn(5,3))
    assert z.shape==(5,8)

def test_scratch():
    m=ScratchWorldModel(9,hidden_dim=32)
    out=m(torch.randn(4,9),torch.randn(4,3),torch.randn(4,9))
    assert out["pred_next_state"].shape==(4,9)
