from functools import lru_cache
from typing import List, Tuple

import numpy as np
import os
from mmengine.dataset import BaseDataset

from mmpretrain.registry import DATASETS, TRANSFORMS

@DATASETS.register_module()
class P12Dataset(BaseDataset):
    def __init__(self, split_index, split_mode, **kwargs):
        self.split_index = split_index
        self.split_mode = split_mode
        super().__init__(**kwargs)

    def load_data_list(self) -> List[dict]:
        all_data_list = np.load(
            os.path.join(self.data_root, 'processed_data/PTdict_list.npy'),
            allow_pickle=True
        )
        split_ids = np.load(
            os.path.join(self.data_root, f'splits/phy12_split{self.split_index}.npy'),
            allow_pickle=True
        )

        ann_path = self.ann_file
        ann_path = os.path.join(ann_path)
        labels = np.load(ann_path, allow_pickle=True)

        if self.split_mode not in ['train', 'val', 'test']:
            raise ValueError(f"Invalid split mode: {self.split_mode}")

        if self.split_mode == 'train':
            indices = split_ids[0]
        elif self.split_mode == 'val':
            indices = split_ids[1]
        else:
            indices = split_ids[2]

        # split 中是样本下标，统一转 int 并校验范围
        indices = [int(i) for i in np.asarray(indices).tolist()]
        n = len(all_data_list)
        valid_indices = [i for i in indices if 0 <= i < n]
        if len(valid_indices) != len(indices):
            bad = len(indices) - len(valid_indices)
            raise IndexError(
                f'{bad} split indices are out of range. '
                f'Valid range is [0, {n - 1}], got total {len(indices)} indices.'
            )

        id2label = {int(row[0]): int(row[-1]) for row in labels}

        data_list = []
        for idx in valid_indices:
            data_dict = all_data_list[idx]
            sample_id = int(data_dict['id'])

            if sample_id not in id2label:
                raise KeyError(f"ID {sample_id} not found in labels file: {ann_path}")

            item = dict(data_dict)
            item['gt_label'] = id2label[sample_id]
            data_list.append(item)
        if len(data_list) == 0:
            raise RuntimeError(
                f'Empty data_list after split filtering: '
                f'split_mode={self.split_mode}, split_index={self.split_index}'
            )

        # 始终用训练集统计量做归一化（对齐原版 KEDGN，避免 val/test 数据泄漏）
        mf, stdf, ms, ss = _compute_train_stats(
            self.data_root, self.split_index
        )
        for item in data_list:
            item['mf'] = mf
            item['stdf'] = stdf
            item['ms'] = ms
            item['ss'] = ss
        return data_list


@lru_cache(maxsize=16)
def _compute_train_stats(
    data_root: str, split_index: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """读取指定 split 的训练集样本，计算并缓存特征 / 静态特征的均值与标准差。"""
    all_data_list = np.load(
        os.path.join(data_root, 'processed_data/PTdict_list.npy'),
        allow_pickle=True,
    )
    split_ids = np.load(
        os.path.join(data_root, f'splits/phy12_split{split_index}.npy'),
        allow_pickle=True,
    )
    train_indices = [int(i) for i in np.asarray(split_ids[0]).tolist()]
    n = len(all_data_list)
    train_indices = [i for i in train_indices if 0 <= i < n]
    if len(train_indices) == 0:
        raise RuntimeError(
            f'No valid train indices for split_index={split_index} under {data_root}.'
        )

    train_arrs = np.array(
        [all_data_list[i]['arr'] for i in train_indices]
    )
    train_static = np.array(
        [all_data_list[i]['extended_static'] for i in train_indices]
    )
    mf, stdf = getStats(train_arrs)
    ms, ss = getStats_static(train_static)
    return mf, stdf, ms, ss

def getStats(P_tensor):
    N, T, F = P_tensor.shape
    Pf = P_tensor.transpose((2, 0, 1)).reshape(F, -1)
    mf = np.zeros((F, 1))# （36，1）
    stdf = np.ones((F, 1))
    eps = 1e-7
    for f in range(F):
        vals_f = Pf[f, :]
        vals_f = vals_f[vals_f > 0]
        if vals_f.size == 0:
            mf[f] = 0.0
        else:
            mf[f] = np.mean(vals_f)
        stdf[f] = np.std(vals_f)
        # stdf[f] = np.max([stdf[f], eps])
    return mf, stdf

def getStats_static(P_tensor, dataset='P12'):
    N, S = P_tensor.shape
    Ps = P_tensor.transpose((1, 0))
    ms = np.zeros((S, 1))
    ss = np.ones((S, 1))

    if dataset == 'P12' or dataset == 'physionet':
        # ['Age' 'Gender=0' 'Gender=1' 'Height' 'ICUType=1' 'ICUType=2' 'ICUType=3' 'ICUType=4' 'Weight']
        bool_categorical = [0, 1, 1, 0, 1, 1, 1, 1, 0]
    elif dataset == 'P19':
        # ['Age' 'Gender' 'Unit1' 'Unit2' 'HospAdmTime' 'ICULOS']
        bool_categorical = [0, 1, 0, 0, 0, 0]

    for s in range(S):
        if bool_categorical[s] == 0:  # if not categorical
            vals_s = Ps[s, :]
            vals_s = vals_s[vals_s > 0]
            ms[s] = np.mean(vals_s)
            ss[s] = np.std(vals_s)
    return ms, ss