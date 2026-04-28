import numpy as np
import torch
from mmcv.transforms import BaseTransform
from mmpretrain.registry import TRANSFORMS
from mmpretrain.structures import DataSample


@TRANSFORMS.register_module()
class TimeSeriesNormalize(BaseTransform):
    """对每条样本沿特征轴做 z-score 归一化（baseline 模型用）。"""

    def __init__(self, eps: float = 1e-6):
        self.eps = eps

    def transform(self, results: dict):
        data = np.asarray(results['arr'], dtype=np.float32)  # (T, F)

        mean = data.mean(axis=1, keepdims=True)              # (T, 1)
        std = data.std(axis=1, keepdims=True)                # (T, 1)
        std = np.maximum(std, self.eps)

        results['arr'] = (data - mean) / std
        return results


@TRANSFORMS.register_module()
class TimeSeriesPaddings(BaseTransform):
    """把 arr 沿时间或特征轴 pad / 截断到固定长度（baseline 模型用）。"""

    def __init__(self, max_length: int, mode: str = 'pre'):
        self.mode = mode
        self.max_length = max_length

    def transform(self, results: dict):
        arr = np.asarray(results['arr'], dtype=np.float32)

        if self.mode == 'pre':
            if arr.shape[0] > self.max_length:
                arr = arr[:self.max_length, :]
            elif arr.shape[0] < self.max_length:
                arr = np.pad(
                    arr,
                    ((0, self.max_length - arr.shape[0]), (0, 0)),
                    mode='constant',
                    constant_values=0.0,
                )
        elif self.mode == 'post':
            if arr.shape[1] > self.max_length:
                arr = arr[:, :self.max_length]
            elif arr.shape[1] < self.max_length:
                arr = np.pad(
                    arr,
                    ((0, 0), (0, self.max_length - arr.shape[1])),
                    mode='constant',
                    constant_values=0.0,
                )
        else:
            raise ValueError(f'Invalid mode: {self.mode}')

        results['arr'] = arr.astype(np.float32, copy=False)
        return results


@TRANSFORMS.register_module()
class TensorizeNormalizeExtractFeature(BaseTransform):
    """单样本版本的 KEDGN ``tensorize_normalize_extract_feature``。

    对应 ``KEDGN-master/utils.py`` 里同名函数的逐样本逻辑：
    时间归一化、生成 0/1 mask、计算 avg_interval、用训练集统计量做 z-score
    归一化、把 mask 拼到值后面、归一化静态特征。最后直接 pack 成
    mmpretrain 训练循环需要的 dict。

    输入 ``results`` 必含字段（来自 :class:`P12Dataset` 注入）::

        arr             ndarray (T, F)         原始观测值，0 表示缺失
        time            ndarray (T,) / (T, F)  原始时间戳
        extended_static ndarray (D,)           静态特征
        length          数值                   真实序列长度
        gt_label        int                    类别标签
        mf, stdf        ndarray (F,) / (F, 1)  训练集每特征均值 / 标准差
        ms, ss          ndarray (D,) / (D, 1)  训练集每静态特征均值 / 标准差
        id              int (可选)             样本 id，会写进 DataSample 的 metainfo

    输出 dict 字段（被 dataloader 直接喂给 model.forward）::

        inputs       FloatTensor (T, 2F)  归一化值 + 0/1 mask 在特征维拼接
        static       FloatTensor (D,)     归一化后的静态特征
        avg_interval FloatTensor (T, F)   每观测点前后采样间隔的平均
        length       FloatTensor (1,)     真实序列长度
        time         FloatTensor (T, F)   归一化后的时间戳
        data_samples DataSample           携带 gt_label 等元信息
    """

    EPS = 1e-18

    def transform(self, results: dict) -> dict:
        arr = np.asarray(results['arr'], dtype=np.float64)
        T, F = arr.shape

        time_raw = np.asarray(results['time'], dtype=np.float64)
        time_arr = time_raw / 60.0 if T == 60 else time_raw / 2880.0

        extended_static = np.asarray(
            results['extended_static'], dtype=np.float64
        ).reshape(-1)
        length = float(np.asarray(results['length']).reshape(-1)[0])

        mask = (arr > 0).astype(np.float64)  # (T, F)

        avg_interval = self._compute_avg_interval(mask, length, T, F)

        mf = np.asarray(results['mf'], dtype=np.float64).reshape(-1)
        stdf = np.asarray(results['stdf'], dtype=np.float64).reshape(-1)
        normalized = (arr - mf[None, :]) / (stdf[None, :] + self.EPS)
        normalized = normalized * mask  # 缺失位置置 0
        inputs = np.concatenate([normalized, mask], axis=1)  # (T, 2F)

        ms = np.asarray(results['ms'], dtype=np.float64).reshape(-1)
        ss = np.asarray(results['ss'], dtype=np.float64).reshape(-1)
        static_norm = (extended_static - ms) / (ss + self.EPS)
        static_norm[static_norm <= 0] = 0.0

        if time_arr.ndim == 1:
            time_tensor = np.broadcast_to(time_arr[:, None], (T, F)).copy()
        else:
            time_tensor = time_arr

        data_sample = DataSample()
        data_sample.set_gt_label(torch.tensor(results['gt_label'], dtype=torch.long))
        if 'id' in results:
            try:
                data_sample.set_field(int(results['id']), 'id', field_type='metainfo')
            except (TypeError, ValueError):
                pass

        return dict(
            inputs=torch.from_numpy(inputs.astype(np.float32)),
            static=torch.from_numpy(static_norm.astype(np.float32)),
            avg_interval=torch.from_numpy(avg_interval.astype(np.float32)),
            length=torch.tensor([length], dtype=torch.float32),
            time=torch.from_numpy(time_tensor.astype(np.float32)),
            data_samples=data_sample,
        )

    @staticmethod
    def _compute_avg_interval(
        mask: np.ndarray, length: float, T: int, F: int
    ) -> np.ndarray:
        """对每个特征独立计算每个观测点的平均采样间隔。

        与原 KEDGN 完全一致：每个观测点取 (左间隔 + 右间隔) / 2，
        左间隔 = 距上一个观测点的步数（首点用其自身索引），
        右间隔 = 距下一个观测点的步数（末点用 length - idx）。
        """
        avg_interval = np.zeros((T, F), dtype=np.float64)
        for j in range(F):
            idx_not_zero = np.where(mask[:, j])[0]
            if idx_not_zero.size == 0:
                continue
            if idx_not_zero.size == 1:
                avg_interval[idx_not_zero, j] = length / 2.0
                continue
            diffs = idx_not_zero[1:] - idx_not_zero[:-1]
            right_interval = np.append(diffs, length - idx_not_zero[-1])
            left_interval = np.insert(diffs, 0, idx_not_zero[0])
            avg_interval[idx_not_zero, j] = (left_interval + right_interval) / 2.0
        return avg_interval
