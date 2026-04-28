from typing import List, Optional, Sequence

import numpy as np
import torch
from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger
from mmpretrain.registry import METRICS
from mmpretrain.structures import DataSample
from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
)


@METRICS.register_module()
class MultiClassPRF1AUCMetric(BaseMetric):
    """多分类指标:
    - precision / recall / f1-score
    - AUROC (OvR)
    - AUPRC

    期望 process() 输入的 data_samples 中包含:
    - gt_label: shape (1,) 或标量类别 id
    - pred_score: shape (num_classes,) softmax 概率
    """

    default_prefix: Optional[str] = "multi_cls"

    def __init__(
        self,
        average: str = "macro",   # 'macro' | 'weighted' | 'micro'
        nan_to_num: Optional[float] = None,
        collect_device: str = "cpu",
        prefix: Optional[str] = None,
    ) -> None:
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.average = average
        self.nan_to_num = nan_to_num

    def process(self, data_batch, data_samples: Sequence[DataSample]) -> None:
        for sample in data_samples:
            gt_label = sample['gt_label']
            pred_score = sample['pred_score']

            if isinstance(gt_label, torch.Tensor):
                gt_label = gt_label.detach().cpu().view(-1)
                gt_label = int(gt_label[0].item())
            else:
                gt_label = int(gt_label)

            if isinstance(pred_score, torch.Tensor):
                pred_score = pred_score.detach().cpu().float().numpy()
            else:
                pred_score = np.asarray(pred_score, dtype=np.float32)

            self.results.append({
                "gt_label": gt_label,
                "pred_score": pred_score
            })

    def compute_metrics(self, results: List[dict]) -> dict:
        logger: MMLogger = MMLogger.get_current_instance()

        y_true = np.array([res["gt_label"] for res in results], dtype=np.int64)
        y_prob = np.stack([res["pred_score"] for res in results], axis=0)  # (N, C)
        y_pred = np.argmax(y_prob, axis=1)

        num_classes = y_prob.shape[1]
        classes = np.arange(num_classes)

        # PRF1
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average=self.average, zero_division=0
        )

        # one-hot 标签
        y_true_oh = np.eye(num_classes, dtype=np.float32)[y_true]  # (N, C)

        # AUROC (multiclass OvR)
        try:
            auroc = roc_auc_score(
                y_true_oh, y_prob, average=self.average, multi_class="ovr"
            )
        except ValueError as e:
            logger.warning(f"AUROC 计算失败，返回 NaN。原因: {e}")
            auroc = np.nan

        # AUPRC
        try:
            auprc = average_precision_score(
                y_true_oh, y_prob, average=self.average
            )
        except ValueError as e:
            logger.warning(f"AUPRC 计算失败，返回 NaN。原因: {e}")
            auprc = np.nan

        metrics = {
            "precision": float(precision),
            "recall": float(recall),
            "f1-score": float(f1),
            "auroc": float(auroc),
            "auprc": float(auprc),
        }

        if self.nan_to_num is not None:
            for k, v in metrics.items():
                if np.isnan(v):
                    metrics[k] = float(self.nan_to_num)

        return metrics