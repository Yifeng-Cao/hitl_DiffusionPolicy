import sys
import os
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
sys.path.append(ROOT_DIR)
os.chdir(ROOT_DIR)

import zarr
from diffusion_policy.common.replay_buffer import ReplayBuffer


def _get_data_path(env_var):
    path = os.environ.get(env_var)
    if path is None:
        pytest.skip(f"Set {env_var} to run this data-dependent test.")
    return path

def test():
    import numpy as np
    buff = ReplayBuffer.create_empty_numpy()
    buff.add_episode({
        'obs': np.zeros((100,10), dtype=np.float16)
    })
    buff.add_episode({
        'obs': np.ones((50,10)),
        'action': np.ones((50,2))
    })
    # buff.rechunk(256)
    obs = buff.get_episode(0)

    import numpy as np
    buff = ReplayBuffer.create_empty_zarr()
    buff.add_episode({
        'obs': np.zeros((100,10), dtype=np.float16)
    })
    buff.add_episode({
        'obs': np.ones((50,10)),
        'action': np.ones((50,2))
    })
    obs = buff.get_episode(0)
    buff.set_chunks({
        'obs': (100,10),
        'action': (100,2)
    })


def test_real(tmp_path):
    dist_group = zarr.open(
        _get_data_path('DIFFUSION_POLICY_PUSHT_ZARR_PATH'), 'r')

    buff = ReplayBuffer.create_empty_numpy()
    key, group = next(iter(dist_group.items()))
    for key, group in dist_group.items():
        buff.add_episode(group)

    out_path = str(tmp_path / 'test.zarr')
    out_store = zarr.DirectoryStore(out_path)
    buff.save_to_store(out_store)

    buff = ReplayBuffer.copy_from_path(out_path, store=zarr.MemoryStore())
    buff.pop_episode()


def test_pop():
    import numpy as np
    buff = ReplayBuffer.create_empty_numpy()
    buff.add_episode({'obs': np.zeros((2, 3), dtype=np.float32)})
    buff.add_episode({'obs': np.ones((4, 3), dtype=np.float32)})

    popped = buff.pop_episode()

    assert buff.n_episodes == 1
    assert popped['obs'].shape == (4, 3)
