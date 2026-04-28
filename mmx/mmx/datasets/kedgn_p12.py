from functools import lru_cache
from typing import List, Tuple

import numpy as np
import os
import torch
from mmengine.registry import DATA_SAMPLERS
from mmengine.dataset import BaseDataset
from mmpretrain.registry import DATASETS
from mmpretrain.structures import DataSample


def _get_stats(p_tensor: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    _, _, num_features = p_tensor.shape
    pf = p_tensor.transpose((2, 0, 1)).reshape(num_features, -1)
    mean = np.zeros((num_features, 1))
    std = np.ones((num_features, 1))
    for f_idx in range(num_features):
        vals = pf[f_idx, :]
        vals = vals[vals > 0]
        mean[f_idx] = 0.0 if vals.size == 0 else np.mean(vals)
        std[f_idx] = np.std(vals)
    return mean, std


def _get_static_stats(p_tensor: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    _, num_static = p_tensor.shape
    ps = p_tensor.transpose((1, 0))
    mean = np.zeros((num_static, 1))
    std = np.ones((num_static, 1))
    # P12 extended static:
    # Age, Gender=0, Gender=1, Height, ICUType=1..4, Weight
    bool_categorical = [0, 1, 1, 0, 1, 1, 1, 1, 0]
    for s_idx in range(num_static):
        if bool_categorical[s_idx] == 0:
            vals = ps[s_idx, :]
            vals = vals[vals > 0]
            mean[s_idx] = np.mean(vals)
            std[s_idx] = np.std(vals)
    return mean, std


def _mask_normalize(p_tensor: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    num_samples, timestamps, num_features = p_tensor.shape
    pf = p_tensor.transpose((2, 0, 1)).reshape(num_features, -1)
    mask = 1 * (p_tensor > 0) + 0 * (p_tensor <= 0)
    mask_3d = mask.transpose((2, 0, 1)).reshape(num_features, -1)
    for f_idx in range(num_features):
        pf[f_idx] = (pf[f_idx] - mean[f_idx]) / (std[f_idx] + 1e-18)
    pf = pf * mask_3d
    pnorm_tensor = pf.reshape((num_features, num_samples, timestamps)).transpose((1, 2, 0))
    return np.concatenate([pnorm_tensor, mask], axis=2)


def _mask_normalize_static(p_tensor: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    num_samples, num_static = p_tensor.shape
    ps = p_tensor.transpose((1, 0))
    for s_idx in range(num_static):
        ps[s_idx] = (ps[s_idx] - mean[s_idx]) / (std[s_idx] + 1e-18)
    for s_idx in range(num_static):
        idx_missing = np.where(ps[s_idx, :] <= 0)
        ps[s_idx, idx_missing] = 0
    return ps.reshape((num_static, num_samples)).transpose((1, 0))


def _tensorize_normalize_extract_feature(
    records: np.ndarray,
    labels: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    static_mean: np.ndarray,
    static_std: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    timestamps, num_features = records[0]['arr'].shape
    static_dim = len(records[0]['extended_static'])
    p_tensor = np.zeros((len(records), timestamps, num_features))
    p_time_tensor = np.zeros((len(records), timestamps, num_features))
    p_mask_tensor = np.zeros((len(records), timestamps, num_features))
    p_avg_interval_tensor = np.zeros((len(records), timestamps, num_features))
    p_length_tensor = np.zeros([len(records), 1])
    p_static_tensor = np.zeros((len(records), static_dim))

    for idx in range(len(records)):
        record = dict(records[idx])
        p_tensor[idx] = record['arr']
        time = record['time'] / 60 if timestamps == 60 else record['time'] / 2880
        p_time_tensor[idx] = time
        p_mask_tensor[idx] = record['arr'] > 0
        p_static_tensor[idx] = record['extended_static']
        p_length_tensor[idx] = record['length']

        for feature_idx in range(num_features):
            idx_not_zero = np.where(p_mask_tensor[idx][:, feature_idx])[0]
            if len(idx_not_zero) == 0:
                continue
            if len(idx_not_zero) == 1:
                p_avg_interval_tensor[idx][idx_not_zero, feature_idx] = record['length'] / 2
            else:
                right_interval = np.append(
                    idx_not_zero[1:] - idx_not_zero[:-1],
                    record['length'] - idx_not_zero[-1],
                )
                left_interval = np.insert(
                    idx_not_zero[1:] - idx_not_zero[:-1],
                    0,
                    idx_not_zero[0],
                )
                p_avg_interval_tensor[idx][idx_not_zero, feature_idx] = (
                    left_interval + right_interval) / 2

    p_tensor = _mask_normalize(p_tensor, mean, std)
    p_static_tensor = _mask_normalize_static(p_static_tensor, static_mean, static_std)
    y_tensor = torch.Tensor(labels[:, 0]).type(torch.LongTensor)
    return (
        torch.FloatTensor(p_tensor),
        torch.FloatTensor(p_static_tensor),
        torch.FloatTensor(p_avg_interval_tensor),
        torch.FloatTensor(p_length_tensor),
        torch.Tensor(p_time_tensor),
        y_tensor,
    )


@lru_cache(maxsize=16)
def _load_p12_tensors(data_root: str, split_index: int, split_mode: str):
    records = np.load(
        os.path.join(data_root, 'processed_data/PTdict_list.npy'),
        allow_pickle=True,
    )
    arr_outcomes = np.load(
        os.path.join(data_root, 'processed_data/arr_outcomes.npy'),
        allow_pickle=True,
    )
    idx_train, idx_val, idx_test = np.load(
        os.path.join(data_root, f'splits/phy12_split{split_index}.npy'),
        allow_pickle=True,
    )

    ptrain = records[idx_train]
    y = arr_outcomes[:, -1].reshape((-1, 1))
    ytrain = y[idx_train]

    timestamps, num_features = ptrain[0]['arr'].shape
    static_dim = len(ptrain[0]['extended_static'])
    ptrain_tensor = np.zeros((len(ptrain), timestamps, num_features))
    ptrain_static_tensor = np.zeros((len(ptrain), static_dim))
    for idx in range(len(ptrain)):
        ptrain_tensor[idx] = ptrain[idx]['arr']
        ptrain_static_tensor[idx] = ptrain[idx]['extended_static']

    mean, std = _get_stats(ptrain_tensor)
    static_mean, static_std = _get_static_stats(ptrain_static_tensor)

    if split_mode == 'train':
        selected_records, selected_labels = ptrain, ytrain
    elif split_mode == 'val':
        selected_records, selected_labels = records[idx_val], y[idx_val]
    elif split_mode == 'test':
        selected_records, selected_labels = records[idx_test], y[idx_test]
    else:
        raise ValueError(f'Invalid split mode: {split_mode}')

    return _tensorize_normalize_extract_feature(
        selected_records,
        selected_labels,
        mean,
        std,
        static_mean,
        static_std,
    )


@DATASETS.register_module()
class KEDGNP12Dataset(BaseDataset):
    """P12 dataset tensorized exactly like the original KEDGN code."""

    def __init__(self, split_index: int, split_mode: str, **kwargs):
        self.split_index = split_index
        self.split_mode = split_mode
        super().__init__(**kwargs)

    def full_init(self):
        if self._fully_initialized:
            return
        tensors = _load_p12_tensors(self.data_root, self.split_index, self.split_mode)
        self.inputs, self.static, self.avg_interval, self.length, self.time, self.labels = tensors
        self.data_list = self.load_data_list()
        self.data_list = self.filter_data()
        if self._indices is not None:
            self.data_list = self._get_unserialized_subset(self._indices)
        if self.serialize_data:
            self.data_bytes, self.data_address = self._serialize_data()
        self._fully_initialized = True

    def load_data_list(self) -> List[dict]:
        if not hasattr(self, 'labels'):
            return []
        return [dict(idx=idx, gt_label=int(self.labels[idx])) for idx in range(len(self.labels))]

    def prepare_data(self, idx: int) -> dict:
        if not self._fully_initialized:
            self.full_init()
        data_sample = DataSample()
        data_sample.set_gt_label(self.labels[idx])
        return dict(
            inputs=self.inputs[idx],
            static=self.static[idx],
            avg_interval=self.avg_interval[idx],
            length=self.length[idx],
            time=self.time[idx],
            data_samples=data_sample,
        )


@DATA_SAMPLERS.register_module()
class KEDGNBalancedBatchSampler:
    """Original KEDGN batch construction: half negatives, half upsampled positives."""

    def __init__(self, sampler, batch_size: int, positive_repeat: int = 3, seed: int = 0):
        if batch_size % 2 != 0:
            raise ValueError('KEDGNBalancedBatchSampler requires an even batch_size.')
        self.sampler = sampler
        self.dataset = sampler.dataset
        self.batch_size = batch_size
        self.positive_repeat = positive_repeat
        self.seed = 0 if seed is None else seed
        self.epoch = 0

        labels = self.dataset.labels.detach().cpu().numpy()
        self.idx_0 = np.where(labels == 0)[0]
        self.idx_1 = np.where(labels == 1)[0]
        self.expanded_idx_1 = np.concatenate([self.idx_1] * positive_repeat, axis=0)
        half = int(batch_size / 2)
        self.n_batches = min(len(self.idx_0) // half, len(self.expanded_idx_1) // half)

    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch)
        idx_0 = self.idx_0.copy()
        idx_1 = self.expanded_idx_1.copy()
        rng.shuffle(idx_0)
        rng.shuffle(idx_1)
        half = int(self.batch_size / 2)
        for batch_idx in range(self.n_batches):
            idx0_batch = idx_0[batch_idx * half:(batch_idx + 1) * half]
            idx1_batch = idx_1[batch_idx * half:(batch_idx + 1) * half]
            yield np.concatenate([idx0_batch, idx1_batch], axis=0).tolist()
        self.epoch += 1

    def __len__(self):
        return self.n_batches

    def set_epoch(self, epoch: int):
        self.epoch = epoch
