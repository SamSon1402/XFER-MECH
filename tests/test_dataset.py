from xfermech.data.dataset import _generate_paired
from xfermech.data.environment import TRAIN_EMBODIMENTS

def test_paired_dataset_shapes():
    d=_generate_paired(12,2,seed=5)
    assert d["states"].shape==(12,9)
    assert d["raw_actions"].shape==(12,len(TRAIN_EMBODIMENTS),3)
    assert d["next_states"].shape==(12,9)
