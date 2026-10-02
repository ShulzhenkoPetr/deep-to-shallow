"""Loss functions for fine-tuning the Shrunk model.

AMapTempLoss is the paper's combined objective (Eq. 4)

    L_Comb = w_CE * L_CE + w_D * L_D + w_A * L_A

a temperature-scaled distillation term against the Reference logits (Eq. 2),
a cross-entropy term against the ground truth (Eq. 1), and the activation-map
alignment term (Eq. 3). The weights carry the paper's names: subsection 4.1
reports w_D = 1.97, w_A = 0.14, w_CE = 0.225 (w_CE = 0.5 for low-accuracy
References), so a config can be read against the paper without a translation
table. There is no fourth weight in front of the first two terms - the
``temp_loss_w`` that used to sit there was always 1.0 and had no counterpart in
Eq. 4.
"""
from typing import Callable, Dict

from torch import nn


class CompoundCELoss(nn.Module):
    """Cross-entropy against the Reference predictions and the ground truth."""

    def __init__(self, w_D: float, w_CE: float) -> None:
        super().__init__()

        self.w_D = w_D
        self.w_CE = w_CE

        self.ce_loss_fn = nn.CrossEntropyLoss(reduction='mean')

    def forward(self, preds, targets, gt_classes):
        return self.w_D * self.ce_loss_fn(preds, targets) + self.w_CE * self.ce_loss_fn(preds, gt_classes)


class CompoundTemperatureCELoss(nn.Module):
    """Eq. 1 + Eq. 2: temperature-softened distillation plus ground-truth CE."""

    def __init__(self, T: float, w_D: float, w_CE: float) -> None:
        super().__init__()

        self.T = T
        self.w_D = w_D
        self.w_CE = w_CE

        self.ce_loss_fn = nn.CrossEntropyLoss(reduction='mean')

    def forward(self, student_logits, teacher_logits, gt_classes):
        # KL(teacher || student) over the temperature-softened distributions.
        # Written with log_softmax on both sides rather than softmax().log():
        # a softened probability that underflows to zero makes the latter
        # evaluate 0 * -inf = NaN, which happens once the teacher's logit spread
        # exceeds roughly 100 * T.
        soft_targets = nn.functional.log_softmax(teacher_logits / self.T, dim=-1)
        soft_prob = nn.functional.log_softmax(student_logits / self.T, dim=-1)

        soft_targets_loss = nn.functional.kl_div(
            soft_prob, soft_targets, reduction='batchmean', log_target=True) * (self.T ** 2)

        gt_loss = self.ce_loss_fn(student_logits, gt_classes)

        loss = self.w_D * soft_targets_loss + self.w_CE * gt_loss
        return loss


def _squared_l2(reference_am, shrunk_am):
    """Eq. 3 as written: squared L2 norm per sample, averaged over the batch.

    ``(1/N) sum_n || A_ref(n) - A_s(n) ||_2^2`` - the sum runs over every
    element of one sample's activation map, so this grows with the feature
    map's size, unlike the elementwise mean below.
    """
    difference = (reference_am - shrunk_am).flatten(start_dim=1)
    return difference.pow(2).sum(dim=1).mean()


# Eq. 3 is written with a squared L2 norm; every number in the paper was
# produced with the elementwise L1 below, and w_A = 0.14 was tuned against it.
# Both are defensible and they are not interchangeable - L1 stays the default
# so a config that does not mention the key runs what the tables report.
AMAP_DISTANCES = {
    'L1': nn.L1Loss(reduction='mean'),
    'L2': _squared_l2,
}

DEFAULT_AMAP_DISTANCE = 'L1'


def get_amap_distance(name: str = DEFAULT_AMAP_DISTANCE) -> Callable:
    """The distance used by the activation-alignment term (Eq. 3)."""
    try:
        return AMAP_DISTANCES[name]
    except KeyError:
        raise NotImplementedError(
            f"unknown amap_distance {name!r}; expected one of {sorted(AMAP_DISTANCES)} "
            "('L1' is the elementwise mean every published number was produced with, "
            "'L2' the squared L2 norm of Eq. 3)") from None


class AMapTempLoss(nn.Module):
    """Eq. 4: the combined objective actually used for the paper's results."""

    def __init__(self, config: Dict) -> None:
        super().__init__()

        self.temp_loss = CompoundTemperatureCELoss(
            T=config.T,
            w_D=config.w_D,
            w_CE=config.w_CE,
        )

        self.distance_name = getattr(config, 'amap_distance', DEFAULT_AMAP_DISTANCE)
        self.distance_fn = get_amap_distance(self.distance_name)

        self.w_A = config.w_A

    def forward(self, student_logits, teacher_logits, gt_classes, target_ams, student_ams):
        if not target_ams or not student_ams:
            raise ValueError(
                "AMapTempLoss needs activation maps from both models, but received "
                f"{len(target_ams)} Reference and {len(student_ams)} Shrunk maps. Set "
                "is_with_AMap_loss: True so the probes are created, or pick a criterion "
                "without an activation-alignment term.")
        if len(target_ams) != len(student_ams):
            raise ValueError(
                f"got {len(target_ams)} Reference activation maps but {len(student_ams)} "
                "Shrunk ones; Eq. 3 needs one matching pair per merged block")

        temp_part = self.temp_loss(student_logits, teacher_logits, gt_classes)

        am_diffs = []
        for target_am, student_am in zip(target_ams, student_ams):
            am_diffs.append(self.distance_fn(target_am, student_am))
        am_part = sum(am_diffs) / len(am_diffs)
        return temp_part + self.w_A * am_part
