from __future__ import annotations
import numpy as np

EVENT_NAMES = ["noop", "move", "contact", "push", "grasp", "carry", "release"]

# raw -> canonical action transforms.
# Canonical action = M_e @ raw_action.
EMBODIMENTS = {
    "franka_like": np.array([
        [1.00,  0.00, 0.00],
        [0.00,  1.00, 0.00],
        [0.00,  0.00, 1.00],
    ], dtype=np.float32),
    "niryo_like": np.array([
        [0.78, -0.38,  0.00],
        [0.45,  0.92,  0.00],
        [0.00,  0.00, -1.15],
    ], dtype=np.float32),
    "mobile_arm_like": np.array([
        [1.18,  0.24, 0.00],
        [-0.16, 0.82, 0.00],
        [0.00,  0.00, 0.74],
    ], dtype=np.float32),
    "unitree_like": np.array([
        [0.66,  0.58, 0.00],
        [-0.52, 0.73, 0.00],
        [0.00,  0.00, -0.86],
    ], dtype=np.float32),
}

TRAIN_EMBODIMENTS = ["franka_like", "niryo_like", "mobile_arm_like"]
HELDOUT_EMBODIMENT = "unitree_like"

class CanonicalManipulationEnv:
    """
    Compact manipulation environment used only after actions have been mapped
    into the canonical physical-control basis.
    """

    def __init__(self, num_objects=2, seed=0):
        self.num_objects = num_objects
        self.rng = np.random.default_rng(seed)
        self.max_step = 0.12
        self.contact_radius = 0.16
        self.push_gain = 0.85
        self.state = None

    @property
    def state_dim(self):
        return 3 + 3*self.num_objects

    @property
    def action_dim(self):
        return 3

    def reset(self):
        g = self.rng.uniform(-0.65,0.65,size=2)
        vals = [g[0],g[1],1.0]
        for _ in range(self.num_objects):
            p = self.rng.uniform(-0.72,0.72,size=2)
            vals += [p[0],p[1],0.0]
        self.state = np.asarray(vals,dtype=np.float32)
        return self.state.copy()

    def set_state(self,state):
        state=np.asarray(state,dtype=np.float32)
        if state.shape!=(self.state_dim,):
            raise ValueError(state.shape)
        self.state=state.copy()

    def _sl(self,i):
        b=3+3*i
        return slice(b,b+3)

    def _attached(self,s):
        for i in range(self.num_objects):
            sl=self._sl(i)
            if s[sl.start+2]>0.5:
                return i
        return None

    def _nearest(self,s,g):
        best=(-1,float("inf"))
        for i in range(self.num_objects):
            sl=self._sl(i)
            d=float(np.linalg.norm(s[sl.start:sl.start+2]-g))
            if d<best[1]: best=(i,d)
        return best

    def step_canonical(self, canonical_action):
        if self.state is None:
            raise RuntimeError("reset/set_state first")

        s=self.state.copy()
        a=np.asarray(canonical_action,dtype=np.float32)
        delta=np.clip(a[:2],-self.max_step,self.max_step)
        cmd=float(np.clip(a[2],-1,1))
        g=np.clip(s[:2]+delta,-1.0,1.0)

        sn=s.copy()
        sn[:2]=g
        if cmd<-0.5: sn[2]=0.0
        elif cmd>0.5: sn[2]=1.0

        attached=self._attached(s)
        event="noop"

        if attached is not None:
            sl=self._sl(attached)
            if cmd>0.5:
                sn[sl.start+2]=0.0
                event="release"
            else:
                sn[sl.start:sl.start+2]=g
                event="carry" if np.linalg.norm(delta)>1e-6 else "contact"
        else:
            i,d=self._nearest(s,g)
            sl=self._sl(i)
            if cmd<-0.5 and d<=self.contact_radius:
                sn[sl.start:sl.start+2]=g
                sn[sl.start+2]=1.0
                event="grasp"
            elif d<=self.contact_radius:
                if np.linalg.norm(delta)>0.015:
                    sn[sl.start:sl.start+2]=np.clip(
                        sn[sl.start:sl.start+2]+self.push_gain*delta,-1.0,1.0
                    )
                    event="push"
                else:
                    event="contact"
            elif np.linalg.norm(delta)>1e-6:
                event="move"

        self.state=sn.astype(np.float32)
        return self.state.copy(), EVENT_NAMES.index(event)

def raw_to_canonical(embodiment, raw_action):
    return EMBODIMENTS[embodiment] @ np.asarray(raw_action,dtype=np.float32)

def canonical_to_raw(embodiment, canonical_action):
    return np.linalg.solve(
        EMBODIMENTS[embodiment],
        np.asarray(canonical_action,dtype=np.float32)
    ).astype(np.float32)
