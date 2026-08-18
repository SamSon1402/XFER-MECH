import numpy as np
from xfermech.data.environment import (
    CanonicalManipulationEnv,TRAIN_EMBODIMENTS,canonical_to_raw,raw_to_canonical
)

def test_action_roundtrip():
    a=np.asarray([0.08,-0.04,-0.7],dtype=np.float32)
    for emb in TRAIN_EMBODIMENTS:
        raw=canonical_to_raw(emb,a)
        rec=raw_to_canonical(emb,raw)
        assert np.allclose(a,rec,atol=1e-5)

def test_env_shape():
    env=CanonicalManipulationEnv(num_objects=2,seed=0)
    s=env.reset()
    sn,event=env.step_canonical(np.asarray([0.05,0.0,0.0],dtype=np.float32))
    assert s.shape==(9,)
    assert sn.shape==(9,)
    assert isinstance(event,int)
