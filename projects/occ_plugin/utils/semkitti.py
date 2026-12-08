import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

semantic_kitti_class_frequencies = np.array(
    [
        5.41773033e09,
        1.57835390e07,
        1.25136000e05,
        1.18809000e05,
        6.46799000e05,
        8.21951000e05,
        2.62978000e05,
        2.83696000e05,
        2.04750000e05,
        6.16887030e07,
        4.50296100e06,
        4.48836500e07,
        2.26992300e06,
        5.68402180e07,
        1.57196520e07,
        1.58442623e08,
        2.06162300e06,
        3.69705220e07,
        1.15198800e06,
        3.34146000e05,
    ]
)

kitti_class_names = [
    "empty",
    "car",
    "bicycle",
    "motorcycle",
    "truck",
    "other-vehicle",
    "person",
    "bicyclist",
    "motorcyclist",
    "road",
    "parking",
    "sidewalk",
    "other-ground",
    "building",
    "fence",
    "vegetation",
    "trunk",
    "terrain",
    "pole",
    "traffic-sign",
]


def KL_sep(p, target):
    """
    KL divergence on nonzeros classes
    """
    nonzeros = target != 0
    nonzero_p = p[nonzeros]
    kl_term = F.kl_div(torch.log(nonzero_p), target[nonzeros], reduction="sum")
    return kl_term


def geo_scal_loss(pred, ssc_target, ignore_index=255, non_empty_idx=0):

    # Get softmax probabilities
    pred = F.softmax(pred.float(), dim=1)

    # Compute empty and nonempty probabilities
    empty_probs = pred[:, non_empty_idx]
    nonempty_probs = 1 - empty_probs

    # Remove unknown voxels
    mask = ssc_target != ignore_index
    if not mask.any():
        return pred.sum() * 0.0  # All ignored: no supervision, retain autograd.
    nonempty_target = ssc_target != non_empty_idx
    nonempty_target = nonempty_target[mask].float()
    nonempty_probs = nonempty_probs[mask]
    empty_probs = empty_probs[mask]

    eps = 1e-5
    intersection = (nonempty_target * nonempty_probs).sum()
    precision = intersection / (nonempty_probs.sum()+eps)
    recall = intersection / (nonempty_target.sum()+eps)
    spec = ((1 - nonempty_target) * (empty_probs)).sum() / ((1 - nonempty_target).sum()+eps)

    precision = precision.clamp(0.0, 1.0)
    recall = recall.clamp(0.0, 1.0)
    spec = spec.clamp(0.0, 1.0)
    # Before audit, absent occupied/free targets added constant BCE(0,1)
    # penalties. They have no meaningful recall/specificity target.
    # return (
    #     F.binary_cross_entropy(precision, torch.ones_like(precision))
    #     + F.binary_cross_entropy(recall, torch.ones_like(recall))
    #     + F.binary_cross_entropy(spec, torch.ones_like(spec))
    # )
    loss = pred.sum() * 0.0
    if nonempty_target.sum() > 0:
        loss = loss + F.binary_cross_entropy(precision, torch.ones_like(precision))
        loss = loss + F.binary_cross_entropy(recall, torch.ones_like(recall))
    if (1 - nonempty_target).sum() > 0:
        loss = loss + F.binary_cross_entropy(spec, torch.ones_like(spec))
    return loss


def sem_scal_loss(pred, ssc_target, ignore_index=255):
    # Get softmax probabilities
    pred = F.softmax(pred.float(), dim=1)
    loss = 0
    count = 0
    mask = ssc_target != ignore_index
    if not mask.any():
        return pred.sum() * 0.0
    n_classes = pred.shape[1]
    for i in range(0, n_classes):

        # Get probability of class i
        p = pred[:, i]

        # Remove unknown voxels
        target_ori = ssc_target
        p = p[mask]
        target = ssc_target[mask]

        completion_target = torch.ones_like(target)
        completion_target[target != i] = 0
        completion_target_ori = torch.ones_like(target_ori).float()
        completion_target_ori[target_ori != i] = 0
        if torch.sum(completion_target) > 0:
            count += 1.0
            nominator = torch.sum(p * completion_target)
            loss_class = 0
            if torch.sum(p) > 0:
                precision = nominator / (torch.sum(p))
                precision = precision.clamp(0.0, 1.0)
                loss_precision = F.binary_cross_entropy(
                    precision, torch.ones_like(precision)
                )
                loss_class += loss_precision
            if torch.sum(completion_target) > 0:
                recall = nominator / (torch.sum(completion_target))
                recall = recall.clamp(0.0, 1.0)
                loss_recall = F.binary_cross_entropy(recall, torch.ones_like(recall))
                loss_class += loss_recall
            if torch.sum(1 - completion_target) > 0:
                specificity = torch.sum((1 - p) * (1 - completion_target)) / (
                    torch.sum(1 - completion_target)
                )
                specificity = specificity.clamp(0.0, 1.0)
                loss_specificity = F.binary_cross_entropy(
                    specificity, torch.ones_like(specificity)
                )
                loss_class += loss_specificity
            loss += loss_class
    return loss / count


def CE_ssc_loss(pred, target, class_weights=None, ignore_index=255,
                distance_lambda=0.0, point_cloud_range=None):
    """
    :param: prediction: the predicted tensor, must be [BS, C, ...]

    Optional dense-grid weighting uses physical voxel-center X coordinates:
    w(x) = 1 + distance_lambda * (x / x_max)**2. Class weights and spatial
    weights share the weighted-mean denominator. Zero uses the original CE
    implementation exactly; no additional loss term is introduced.
    """
    distance_lambda = float(distance_lambda)
    if not math.isfinite(distance_lambda) or distance_lambda < 0:
        raise ValueError('distance_lambda must be finite and nonnegative')
    if distance_lambda > 0:
        if pred.ndim != 5 or target.shape != pred.shape[:1] + pred.shape[2:]:
            raise ValueError('Distance-weighted CE requires [B,C,X,Y,Z] logits and [B,X,Y,Z] targets')
        if point_cloud_range is None or len(point_cloud_range) != 6:
            raise ValueError('Distance-weighted CE requires a six-value point_cloud_range')
        bounds = [float(v) for v in point_cloud_range]
        x_min, x_max = bounds[0], bounds[3]
        if not all(math.isfinite(v) for v in bounds) or not 0 <= x_min < x_max:
            raise ValueError('Distance-weighted CE requires finite bounds and 0 <= x_min < x_max')
    if not (target != ignore_index).any():
        # CrossEntropyLoss(mean) otherwise returns NaN for zero valid targets.
        return pred.sum() * 0.0
    if distance_lambda > 0:
        # Accumulate the weighted voxel sum in at least FP32, even under AMP.
        logits = pred.float() if pred.dtype in (torch.float16, torch.bfloat16) else pred
        weights = None if class_weights is None else class_weights.to(logits)
        labels = target.long()
        per_voxel = F.cross_entropy(logits, labels, weight=weights,
                                    ignore_index=ignore_index, reduction='none')
        x = x_min + (torch.arange(pred.shape[2], device=pred.device,
                                  dtype=logits.dtype) + 0.5) * ((x_max-x_min)/pred.shape[2])
        spatial = (1 + distance_lambda * (x/x_max).square())[None, :, None, None]
        valid = labels != ignore_index
        effective = valid.to(logits.dtype)
        if weights is not None:
            # Ignored labels (e.g. 255) must never index the class-weight table.
            effective = effective * weights[labels.masked_fill(~valid, 0)]
        denominator = (effective * spatial).sum()
        if denominator == 0:
            return logits.sum() * 0.0
        return (per_voxel * spatial).sum() / denominator

    # Original unweighted-in-distance CE path, retained for lambda=0.
    criterion = nn.CrossEntropyLoss(
        weight=class_weights, ignore_index=ignore_index, reduction="mean"
    )
    loss = criterion(pred, target.long())

    return loss

def vel_loss(pred, gt):
    return F.l1_loss(pred, gt)
