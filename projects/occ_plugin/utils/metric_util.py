# -*- coding:utf-8 -*-
# author: Xinge
# @file: metric_util.py 

import numpy as np

# Nominal hierarchy boundaries; each metric is an outer rectangle minus the
# previous rectangle. The same X intervals index the optional full-Y profiles.
X_IOU_BANDS = (('near', 0., 12.8), ('mid', 12.8, 25.6), ('far', 25.6, 51.2))
X_IOU_Y_HALF = dict(near=6.4, mid=12.8, far=25.6)
X_IOU_PROTOCOL = 'nested_roi_shells_v1'
X_IOU_KEYS = tuple(f'{kind}_{band}_metric'
                   for band, _, _ in X_IOU_BANDS for kind in ('SC', 'SSC')) + ('SSC_y_profile_metric',)


def forward_band_histograms(pred, gt, pc_range=(0., -25.6, -2.6, 51.2, 25.6, 3.)):
    """Count [GT,prediction] confusions, not per-frame averaged IoUs.

    Inputs are dense [X,Y,Z] class IDs (0=free, 1=background, 2=foreground).
    Ignore GT=255. near=R12.8, mid=R25.6 minus R12.8, far=R51.2 minus R25.6,
    where RL has X=[0,L), Y=[-L/2,L/2), and full Z. These three shells
    partition the full output grid, including near/mid lateral wings.
    """
    pred, gt = np.asarray(pred), np.asarray(gt)
    if pred.ndim != 3 or pred.shape != gt.shape:
        raise ValueError('Expected equally shaped dense [X,Y,Z] labels')
    if len(pc_range) != 6 or not np.allclose(pc_range, (0., -25.6, -2.6, 51.2, 25.6, 3.)):
        raise ValueError('Forward bands require the K-Radar 51.2m occupancy grid')
    valid = gt != 255
    if not np.isin(gt[valid], (0, 1, 2)).all() or not np.isin(pred[valid], (0, 1, 2)).all():
        raise ValueError('Expected free/background/foreground labels')
    x = pc_range[0] + (np.arange(gt.shape[0]) + .5) * (pc_range[3]-pc_range[0])/gt.shape[0]
    y = pc_range[1] + (np.arange(gt.shape[1]) + .5) * (pc_range[4]-pc_range[1])/gt.shape[1]
    result = {}
    # Full-Y per-column confusion counts retain enough information to audit
    # GT + predicted occupancy extents and recompute arbitrary lateral crops.
    y_indices = np.broadcast_to(np.arange(gt.shape[1])[None, :, None], gt.shape)
    y_profiles = []
    previous_roi = np.zeros(gt.shape[:2], dtype=bool)
    for band, lower, upper in X_IOU_BANDS:
        full_mask = valid & ((x >= lower) & (x < upper))[:, None, None]
        profile_ids = (9*y_indices[full_mask] + 3*gt[full_mask].astype(np.int64)
                       + pred[full_mask].astype(np.int64))
        y_profiles.append(np.bincount(profile_ids, minlength=9*gt.shape[1]).reshape(gt.shape[1], 3, 3))
        y_half = X_IOU_Y_HALF[band]
        roi = (((x >= 0) & (x < upper))[:, None]
               & ((y >= -y_half) & (y < y_half))[None, :])
        mask = valid & (roi & ~previous_roi)[:, :, None]
        previous_roi = roi
        p, g = pred[mask].astype(np.int64), gt[mask].astype(np.int64)
        result[f'SSC_{band}_metric'] = np.bincount(3*g+p, minlength=9).reshape(3, 3)
        result[f'SC_{band}_metric'] = np.bincount(
            2*(g != 0).astype(np.int64)+(p != 0), minlength=4).reshape(2, 2)
    result['SSC_y_profile_metric'] = np.stack(y_profiles)
    return result


def nested_roi_shell_histograms(cumulative):
    """Recover exact shell counts from saved nested-ROI confusions, not IoUs."""
    result = {}
    for kind, size in (('SC', 2), ('SSC', 3)):
        nested = [np.asarray(cumulative[key]) for key in
                  (f'{kind}_metric_2', f'{kind}_metric_1', f'{kind}_metric')]
        for matrix in nested:
            if (matrix.shape != (size, size) or not np.isfinite(matrix).all()
                    or (matrix < 0).any() or not np.equal(matrix, np.floor(matrix)).all()):
                raise ValueError(f'Invalid {kind} cumulative confusion counts')
        small, medium, full = [matrix.astype(np.int64) for matrix in nested]
        for band, counts in zip(('near', 'mid', 'far'), (small, medium-small, full-medium)):
            if (counts < 0).any():
                raise ValueError(f'{kind} rectangles are not nested or use different sample sets')
            result[f'{kind}_{band}_metric'] = counts
    return result


def save_occupancy_histograms(path, results):
    """Keep exact dataset counts so later reports do not require inference."""
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = {key: np.asarray(sum(value)) for key, value in results.items()
              if key.startswith(('SC', 'SSC')) and 'metric' in key}
    if any(key in counts for key in X_IOU_KEYS):
        counts['band_protocol'] = np.asarray(X_IOU_PROTOCOL)
    np.savez_compressed(path, **counts)

def fast_hist(pred, label, n):
    k = (label >= 0) & (label < n)
    bin_count = np.bincount(
        n * label[k].astype(int) + pred[k], minlength=n ** 2)
    return bin_count[:n ** 2].reshape(n, n)

def per_class_iu(hist):
    return np.diag(hist) / (hist.sum(1) + hist.sum(0) - np.diag(hist))

def fast_hist_crop(output, target, unique_label):
    hist = fast_hist(output.flatten(), target.flatten(), np.max(unique_label) + 2)
    
    # print('groundtruth noise classified as: ', hist[0])
    # print('predicted noise are actually: ', hist[:, 0])
    
    hist = hist[unique_label + 1, :]
    hist = hist[:, unique_label + 1]
    
    return hist

class SSCMetrics:
    def __init__(self, class_names, ignore_idx=255, empty_idx=None):
        self.class_names = class_names
        self.n_classes = len(class_names)
        self.ignore_idx = ignore_idx
        self.empty_idx = empty_idx
        self.reset()

    def hist_info(self, n_cl, pred, gt):
        assert pred.shape == gt.shape
        k = (gt >= 0) & (gt < n_cl)  # exclude 255
        labeled = np.sum(k)
        correct = np.sum((pred[k] == gt[k]))

        return (
            np.bincount(
                n_cl * gt[k].astype(int) + pred[k].astype(int), minlength=n_cl ** 2
            ).reshape(n_cl, n_cl),
            correct,
            labeled,
        )

    @staticmethod
    def compute_score(hist, correct, labeled):
        iu = np.diag(hist) / (hist.sum(1) + hist.sum(0) - np.diag(hist))
        mean_IU = np.nanmean(iu)
        mean_IU_no_back = np.nanmean(iu[1:])
        freq = hist.sum(1) / hist.sum()
        freq_IU = (iu[freq > 0] * freq[freq > 0]).sum()
        mean_pixel_acc = correct / labeled if labeled != 0 else 0

        return iu, mean_IU, mean_IU_no_back, mean_pixel_acc

    def add_batch(self, y_pred, y_true, nonsurface=None):
        self.count += 1
        mask = y_true != self.ignore_idx
        if self.empty_idx is not None:
            mask = mask & (y_true != self.empty_idx)
        if nonsurface is not None:
            mask = mask & nonsurface
        tp, fp, fn = self.get_score_completion(y_pred, y_true, mask)

        self.completion_tp += tp
        self.completion_fp += fp
        self.completion_fn += fn

        mask = y_true != self.ignore_idx
        if self.empty_idx is not None:
            mask = mask & (y_true != self.empty_idx)
        tp_sum, fp_sum, fn_sum = self.get_score_semantic_and_completion(
            y_pred, y_true, mask
        )
        self.tps += tp_sum
        self.fps += fp_sum
        self.fns += fn_sum

    def get_stats(self):
        if self.completion_tp != 0:
            precision = self.completion_tp / (self.completion_tp + self.completion_fp)
            recall = self.completion_tp / (self.completion_tp + self.completion_fn)
            iou = self.completion_tp / (
                self.completion_tp + self.completion_fp + self.completion_fn
            )
        else:
            precision, recall, iou = 0, 0, 0
        iou_ssc = self.tps / (self.tps + self.fps + self.fns + 1e-5)
        return {
            "precision": precision,
            "recall": recall,
            "iou": iou,
            "iou_ssc": iou_ssc,
            "iou_ssc_mean": np.mean(iou_ssc[1:]),
        }

    def reset(self):

        self.completion_tp = 0
        self.completion_fp = 0
        self.completion_fn = 0
        self.tps = np.zeros(self.n_classes)
        self.fps = np.zeros(self.n_classes)
        self.fns = np.zeros(self.n_classes)

        self.hist_ssc = np.zeros((self.n_classes, self.n_classes))
        self.labeled_ssc = 0
        self.correct_ssc = 0

        self.precision = 0
        self.recall = 0
        self.iou = 0
        self.count = 1e-8
        self.iou_ssc = np.zeros(self.n_classes, dtype=np.float32)
        self.cnt_class = np.zeros(self.n_classes, dtype=np.float32)

    def get_score_completion(self, predict, target, nonempty=None):
        predict = np.copy(predict)
        target = np.copy(target)

        """for scene completion, treat the task as two-classes problem, just empty or occupancy"""
        _bs = predict.shape[0]  # batch size
        # ---- ignore
        predict[target == self.ignore_idx] = 0
        target[target == self.ignore_idx] = 0
        # ---- flatten
        target = target.reshape(_bs, -1)  # (_bs, 129600)
        predict = predict.reshape(_bs, -1)  # (_bs, _C, 129600), 60*36*60=129600
        # ---- treat all non-empty object class as one category, set them to label 1
        b_pred = np.zeros(predict.shape)
        b_true = np.zeros(target.shape)
        b_pred[predict != self.empty_idx] = 1
        b_true[target != self.empty_idx] = 1
        p, r, iou = 0.0, 0.0, 0.0
        tp_sum, fp_sum, fn_sum = 0, 0, 0
        for idx in range(_bs):
            y_true = b_true[idx, :]  # GT
            y_pred = b_pred[idx, :]
            if nonempty is not None:
                nonempty_idx = nonempty[idx, :].reshape(-1)
                y_true = y_true[nonempty_idx == 1]
                y_pred = y_pred[nonempty_idx == 1]

            tp = np.array(np.where(np.logical_and(y_true == 1, y_pred == 1))).size
            fp = np.array(np.where(np.logical_and(y_true != 1, y_pred == 1))).size
            fn = np.array(np.where(np.logical_and(y_true == 1, y_pred != 1))).size
            tp_sum += tp
            fp_sum += fp
            fn_sum += fn
        return tp_sum, fp_sum, fn_sum

    def get_score_semantic_and_completion(self, predict, target, nonempty=None):
        target = np.copy(target)
        predict = np.copy(predict)
        _bs = predict.shape[0]  # batch size
        _C = self.n_classes  # _C = 12
        # ---- ignore
        predict[target == self.ignore_idx] = 0
        target[target == self.ignore_idx] = 0
        # ---- flatten
        target = target.reshape(_bs, -1)  # (_bs, 129600)
        predict = predict.reshape(_bs, -1)  # (_bs, 129600), 60*36*60=129600

        cnt_class = np.zeros(_C, dtype=np.int32)  # count for each class
        iou_sum = np.zeros(_C, dtype=np.float32)  # sum of iou for each class
        tp_sum = np.zeros(_C, dtype=np.int32)  # tp
        fp_sum = np.zeros(_C, dtype=np.int32)  # fp
        fn_sum = np.zeros(_C, dtype=np.int32)  # fn

        for idx in range(_bs):
            y_true = target[idx, :]  # GT
            y_pred = predict[idx, :]
            if nonempty is not None:
                nonempty_idx = nonempty[idx, :].reshape(-1)
                y_pred = y_pred[
                    np.where(np.logical_and(nonempty_idx == 1, y_true != self.ignore_idx))
                ]
                y_true = y_true[
                    np.where(np.logical_and(nonempty_idx == 1, y_true != self.ignore_idx))
                ]
            for j in range(_C):  # for each class
                tp = np.array(np.where(np.logical_and(y_true == j, y_pred == j))).size
                fp = np.array(np.where(np.logical_and(y_true != j, y_pred == j))).size
                fn = np.array(np.where(np.logical_and(y_true == j, y_pred != j))).size

                tp_sum[j] += tp
                fp_sum[j] += fp
                fn_sum[j] += fn

        return tp_sum, fp_sum, fn_sum
