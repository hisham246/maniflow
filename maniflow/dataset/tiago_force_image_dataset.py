"""TiagoImageDataset plus the training-only CaMI signals (see maniflow/model/cami.py).

Differences from the parent:
  - `force` [T, 3] (N) and `contact_label` [T] over the whole window, on the same time steps as state and action;
  - images stay uint8 (converted on the GPU): `n_obs_steps` is K = 6 frames here, 12 MB per sample as float32;
  - images are memory-mapped from <zarr>_images/<key>.npy (written on first use) instead of loaded into RAM, so runs on
    the same zarr share one copy in the page cache. Pivot is 16 GB per process otherwise.
"""
import fcntl
import json
import os
import numpy as np
import zarr
from termcolor import cprint
from maniflow.common.replay_buffer import ReplayBuffer
from maniflow.dataset.tiago_image_dataset import TiagoImageDataset, DEFAULT_CAMERAS

# contact force with the pre-contact offset removed and 0 outside contact; the first one in the zarr is used
FORCE_KEYS = ('sea_force_contact', 'external_wrench_contact')


def memmap_images(zarr_path, key):
    """Uncompressed copy of data/<key>, opened read-only; (re)written when missing or older than the zarr array."""
    zarr_path = str(zarr_path).rstrip('/')
    src = zarr.open(zarr_path, 'r')['data'][key]
    cache = zarr_path[:-len('.zarr')] + '_images' if zarr_path.endswith('.zarr') else zarr_path + '_images'
    os.makedirs(cache, exist_ok=True)
    npy, info = f'{cache}/{key}.npy', f'{cache}/{key}.json'
    stamp = {'shape': list(src.shape), 'mtime': os.stat(f'{zarr_path}/data/{key}').st_mtime}
    with open(f'{cache}/.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)                # runs started together: one writes, the others wait
        if not (os.path.exists(npy) and os.path.exists(info) and json.load(open(info)) == stamp):
            cprint(f'Writing {npy} ({src.nbytes / 1e9:.1f} GB)', 'yellow')
            out = np.lib.format.open_memmap(npy + '.tmp', mode='w+', dtype=src.dtype, shape=src.shape)
            for i in range(0, src.shape[0], src.chunks[0]):
                out[i:i + src.chunks[0]] = src[i:i + src.chunks[0]]
            out.flush()
            del out
            os.replace(npy + '.tmp', npy)
            json.dump(stamp, open(info, 'w'))
    return np.load(npy, mmap_mode='r')


class TiagoForceImageDataset(TiagoImageDataset):
    def __init__(self, zarr_path, cameras=None, force_key=None, contact_key='contact', **kwargs):
        cams = dict(cameras) if cameras is not None else dict(DEFAULT_CAMERAS)
        present = set(zarr.open(zarr_path, 'r')['data'].array_keys())
        self.force_key = force_key or next((k for k in FORCE_KEYS if k in present), None)
        self.contact_key = contact_key
        if self.force_key not in present or contact_key not in present:
            raise KeyError(f'{zarr_path} needs {contact_key!r} and one of {FORCE_KEYS}; it has {sorted(present)}')
        cprint(f'CaMI force: data/{self.force_key}, contact: data/{contact_key}', 'green')
        super().__init__(zarr_path, cameras=cams, **kwargs)

    def _load_buffer(self, zarr_path):
        buffer = ReplayBuffer.copy_from_path(zarr_path, keys=['state', 'action', self.force_key, self.contact_key])
        for key in self.cameras.values():
            buffer.root['data'][key] = memmap_images(zarr_path, key)
        return buffer

    def _sample_to_data(self, sample):
        obs = {k: np.ascontiguousarray(sample[z][:self.n_obs_steps]) for k, z in self.cameras.items()}
        obs['agent_pos'] = sample['state'].astype(np.float32)
        return {'obs': obs, 'action': sample['action'].astype(np.float32),
                'force': sample[self.force_key][:, :3].astype(np.float32),
                'contact_label': (sample[self.contact_key] > 0).astype(np.float32)}
