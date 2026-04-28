from mmcv.transforms import BaseTransform
from mmpretrain.registry import TRANSFORMS
from mmpretrain.structures import DataSample

import torch
import numpy as np
from mmengine.utils import is_str
from collections.abc import Sequence


def to_tensor(data):
    if isinstance(data, torch.Tensor):
        return data
    elif isinstance(data, np.ndarray):
        return torch.from_numpy(data)
    elif isinstance(data, Sequence) and not is_str(data):
        return torch.tensor(data)
    elif isinstance(data, int):
        return torch.LongTensor([data])
    elif isinstance(data, float):
        return torch.FloatTensor([data])
    else:
        raise TypeError(
            f'Type {type(data)} cannot be converted to tensor.'
            'Supported types are: `numpy.ndarray`, `torch.Tensor`, '
            '`Sequence`, `int` and `float`')


@TRANSFORMS.register_module()
class TSPackInputs(BaseTransform):

    DEFAULT_META_KEYS = ('id', 'static', 'extended_static', 'length')

    def __init__(self,
                 input_key='arr',
                 algorithm_keys=(),
                 meta_keys=DEFAULT_META_KEYS):
        self.input_key = input_key
        self.algorithm_keys = algorithm_keys
        self.meta_keys = meta_keys

    def transform(self, results: dict) -> dict:
        packed_results = dict()
        if self.input_key in results:
            input_ = results[self.input_key]
            packed_results['inputs'] = to_tensor(input_).to(torch.float32)

        if 'time' in results:
            packed_results['time'] = to_tensor(results['time']).to(torch.long)

        if 'static' in results:
            packed_results['static'] = to_tensor(results['static']).to(torch.float32)

        if 'extended_static' in results:
            packed_results['extended_static'] = to_tensor(results['extended_static']).to(torch.float32)


        data_sample = DataSample()
        data_sample.set_gt_label(torch.tensor(results['gt_label'], dtype=torch.long))

        # Set meta keys
        for key in self.meta_keys:
            if key in results:
                data_sample.set_field(results[key], key, field_type='metainfo')

        packed_results['data_samples'] = data_sample
        return packed_results