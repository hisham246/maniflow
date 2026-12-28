"""TIAGo image dataset: RoboTwinImageDataset with both cameras (scene + wrist) instead of head_camera only.

Sampling, normalisation (action fitted, images and agent_pos identity) and the image scaling are kept
identical to RoboTwinImageDataset so the 2D ManiFlow baseline behaves the same way.

Memory: only the first n_obs_steps image frames of each sample are loaded and returned (the policy only
uses obs[:, :n_obs_steps]). Returning all `horizon` frames as float32 costs ~30 MB per sample with two
240x320 cameras, which OOM-kills the dataloader workers at batch 128 x 8 workers.
"""
import numpy as np
from maniflow.common.replay_buffer import ReplayBuffer
from maniflow.common.sampler import SequenceSampler, get_val_mask, downsample_mask
from maniflow.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from maniflow.dataset.robotwin_image_dataset import RoboTwinImageDataset
from termcolor import cprint

# obs key -> zarr key
DEFAULT_CAMERAS = {'head_cam': 'head_camera', 'wrist_cam': 'wrist_camera'}


class TiagoImageDataset(RoboTwinImageDataset):
    def __init__(self,
            zarr_path,
            horizon=1,
            pad_before=0,
            pad_after=0,
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None,
            task_name=None,
            cameras=None,
            n_obs_steps=None,
            **kwargs
            ):
        # deliberately not calling RoboTwinImageDataset.__init__ (it hard-codes head_camera)
        self.task_name = task_name
        self.cameras = dict(cameras) if cameras is not None else dict(DEFAULT_CAMERAS)
        cprint(f'Loading TiagoImageDataset from {zarr_path}, cameras {self.cameras}', 'green')

        self.n_obs_steps = n_obs_steps
        self.key_first_k = {z: n_obs_steps for z in self.cameras.values()} if n_obs_steps else dict()

        self.replay_buffer = self._load_buffer(zarr_path)

        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes,
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        if max_train_episodes is None:
            max_train_episodes = self.replay_buffer.n_episodes - np.sum(val_mask)
        cprint(f'Maximum training episodes: {max_train_episodes}', 'yellow')
        cprint(f'Validation ratio: {val_ratio}', 'yellow')
        train_mask = downsample_mask(mask=train_mask, max_n=max_train_episodes, seed=seed)
        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=horizon,
            pad_before=pad_before,
            pad_after=pad_after,
            key_first_k=self.key_first_k,
            episode_mask=train_mask)
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after

        self.zarr_path = zarr_path
        self.train_episodes_num = np.sum(train_mask)
        self.val_episodes_num = np.sum(val_mask)

    def _load_buffer(self, zarr_path):
        return ReplayBuffer.copy_from_path(zarr_path, keys=list(self.cameras.values()) + ['state', 'action'])

    def get_validation_dataset(self):
        val_set = super().get_validation_dataset()
        val_set.sampler.key_first_k = self.key_first_k
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        normalizer = LinearNormalizer()
        normalizer.fit(data={'action': self.replay_buffer['action']}, last_n_dims=1, mode=mode, **kwargs)
        for obs_key in self.cameras:
            normalizer[obs_key] = SingleFieldLinearNormalizer.create_identity()
        normalizer['agent_pos'] = SingleFieldLinearNormalizer.create_identity()
        return normalizer

    def _sample_to_data(self, sample):
        T_img = self.n_obs_steps if self.n_obs_steps else sample['action'].shape[0]
        obs = {k: sample[z][:T_img].astype(np.float32) / 255.0 for k, z in self.cameras.items()}  # (To, 3, 240, 320)
        obs['agent_pos'] = sample['state'].astype(np.float32)
        return {'obs': obs, 'action': sample['action'].astype(np.float32)}
