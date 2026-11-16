import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from losses.oim import OIM


class XBMMultiPosLoss(nn.Module):
    """Cross-batch memory of per-(identity, frame) mean embeddings (XBM) with a SupCon-style multi-positive loss:
    each labeled box is scored against the queue and pulled to every entry of its identity from another frame.
    With exact (xbm_exact_memory), only the labeled GT rows are enqueued and only the labeled non-GT rows are anchors."""

    def __init__(self, num_features, num_pids, size, scalar, dtype):
        super(XBMMultiPosLoss, self).__init__()
        # Each process fills its own queue; multi-GPU would need the all-gather of OIMLoss._update_banks.
        assert not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1), 'xbm (configs/loss.py oim_xbm_multi_pos) is single-process only: set it False for multi-GPU training'
        self.num_pids = num_pids
        self.size = size
        self.scalar = scalar
        self.register_buffer("feats", torch.zeros(size, num_features, dtype=dtype))
        self.register_buffer("pids", torch.full((size,), -1, dtype=torch.long))  # -1 = empty slot
        self.register_buffer("frames", torch.full((size,), -1, dtype=torch.long))
        self.register_buffer("header", torch.zeros((), dtype=torch.long))
        # Loss gate: 0 before config.xbm_start_epoch, 1 from it on; set per epoch by train.py.
        self.register_buffer("active", torch.zeros((), dtype=torch.float32))

    def forward(self, inputs, roi_label, frame_ids, exact=None):
        label = torch.cat(roi_label) - 1  # background -1, labeled 0..num_pids-1, unlabeled >= num_pids
        inds = (label >= 0) & (label < self.num_pids)
        if exact is not None:
            # xbm_exact_memory: entries from the GT (exact) rows, anchors = the loose rows (retrieval's detection-vs-GT pairing).
            write, inds = inds & exact, inds & ~exact
        x, y, f = inputs[inds], label[inds], frame_ids[inds]

        # fp32 logits against a clone, so the in-place enqueue below never touches the operand saved for backward
        logits = OIM.apply(x, self.feats.clone()) * self.scalar
        same_pid = y[:, None] == self.pids[None, :]
        same_frame = f[:, None] == self.frames[None, :]
        pos = same_pid & ~same_frame
        # Softmax over filled slots except the anchor's own (identity, frame) entry; a finite fill keeps empty rows NaN-free.
        keep = (self.pids >= 0)[None, :] & ~(same_pid & same_frame)
        logits = logits.masked_fill(~keep, -1e4)
        log_prob = logits - logits.logsumexp(dim=1, keepdim=True)
        num_pos = pos.sum(dim=1)
        loss_per_anchor = -torch.where(pos, log_prob, 0.0).sum(dim=1) / num_pos.clamp(min=1)
        has_pos = num_pos > 0
        loss = (loss_per_anchor * has_pos).sum() / has_pos.sum().clamp(min=1)

        if exact is None:
            self._enqueue(x, y, f)
        else:
            self._enqueue(inputs[write], label[write], frame_ids[write])
        return loss * self.active

    @torch.no_grad()
    def _enqueue(self, x, y, f):
        """FIFO-writes one entry per (identity, frame) of this step: the L2-normalised mean of its boxes' embeddings."""
        key, inv = torch.unique(f * self.num_pids + y, return_inverse=True)
        sums = torch.zeros(key.numel(), x.size(1), dtype=torch.float32, device=x.device).index_add_(0, inv, x.float())
        slots = (self.header + torch.arange(key.numel(), device=x.device)) % self.size
        self.feats[slots] = F.normalize(sums, dim=1).to(self.feats.dtype)
        self.pids[slots] = key % self.num_pids
        self.frames[slots] = key // self.num_pids
        self.header.copy_((self.header + key.numel()) % self.size)


def queue_pos_neg(pids, frames, y, f):
    """Same split as XBMMultiPosLoss: positives = the anchor's identity in another frame, negatives = filled other-identity
    slots; the anchor's own (identity, frame) entry and empty slots are in neither."""
    same_pid = y[:, None] == pids[None, :]
    same_frame = f[:, None] == frames[None, :]
    return same_pid & ~same_frame, (pids >= 0)[None, :] & ~same_pid


@torch.no_grad()
def lambda_ap_pair_weights(scores, pos, neg, k):
    """[A, k, Q] weights of the (positive slot, queue entry) pairs and the [A, k] positive slot indices; a weight is the
    exact AP change of the pair crossing as neighbours in the anchor's current hard ranking (0 for non-negatives)."""
    order = scores.masked_fill(~(pos | neg), float('-inf')).sort(dim=1, descending=True, stable=True).indices
    rank = torch.empty_like(order).scatter_(1, order, torch.arange(1, order.size(1) + 1, device=order.device).expand_as(order))
    # Positives at or above each entry: a positive's own index m among positives, a negative's count a of positives above it.
    cum = pos.gather(1, order).cumsum(dim=1).gather(1, rank - 1)
    r = rank.to(scores.dtype)
    # |AP change| when the entry at rank r swaps with an other-kind entry right below it:
    # (a + 1) / (P r (r + 1)) for a negative, m / (P r (r + 1)) for a positive.
    cross = (cum + neg).to(scores.dtype) / (pos.sum(dim=1, keepdim=True).clamp(min=1).to(scores.dtype) * r * (r + 1))
    slot = scores.masked_fill(~pos, float('-inf')).topk(k, dim=1).indices
    neg_above = rank[:, None, :] < rank.gather(1, slot)[:, :, None]
    # A pair crosses at the upper member's rank, so it takes the upper member's swap weight.
    weight = torch.where(neg_above, cross[:, None, :], cross.gather(1, slot)[:, :, None])
    return weight * (neg[:, None, :] & pos.gather(1, slot)[:, :, None]), slot


def lambda_ap_pair_loss(scores, pos, neg, kappa):
    """Per-anchor LambdaRank loss for AP on fp32 scores [A, Q]: sum over (positive, negative) pairs of the exact-AP pair
    weight times softplus(kappa * (s_n - s_p)); no sigmoid relaxation of the rank."""
    num_pos = pos.sum(dim=1)
    k = int(num_pos.max()) if num_pos.numel() else 0
    if k == 0:
        return (scores * 0).sum(dim=1)
    weight, slot = lambda_ap_pair_weights(scores, pos, neg, k)
    pair = F.softplus(kappa * (scores[:, None, :] - scores.gather(1, slot)[:, :, None]))
    return (weight * pair).sum(dim=(1, 2))


class XBMLambdaAPLoss(XBMMultiPosLoss):
    """XBMMultiPosLoss plus a LambdaRank term for AP on the same queue snapshot; forward returns (multi-positive, LambdaAP)."""

    def forward(self, inputs, roi_label, frame_ids, exact=None):
        label = torch.cat(roi_label) - 1
        inds = (label >= 0) & (label < self.num_pids)
        if exact is not None:
            inds = inds & ~exact  # xbm_exact_memory: the same loose-row anchors as the multi-positive term
        x, y, f = inputs[inds], label[inds], frame_ids[inds]
        pos, neg = queue_pos_neg(self.pids, self.frames, y, f)
        # Scored before the parent's enqueue, i.e. against the same queue the multi-positive term sees.
        per_anchor = lambda_ap_pair_loss(OIM.apply(x, self.feats.clone()), pos, neg, self.scalar)
        has_pos = pos.any(dim=1)
        loss = (per_anchor * has_pos).sum() / has_pos.sum().clamp(min=1)
        return super().forward(inputs, roi_label, frame_ids, exact), loss * self.active


def relational_profile_kd(x, y, lut, feats, pids, pos, kappa):
    """Per-anchor KL(teacher || student) over the LUT identities other than the anchor's: student = softmax(kappa * cos(x, LUT)),
    teacher = mean of each positive queue entry's same distribution (no grad); returns (kl [A], has_teacher [A])."""
    own = F.one_hot(y, lut.size(0)).bool()
    student = (OIM.apply(x, lut.clone()) * kappa).masked_fill(own, -1e4).log_softmax(dim=1)
    with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
        ent_own = pids[:, None] == torch.arange(lut.size(0), device=pids.device)[None, :]
        ent_p = (feats.float().mm(lut.float().t()) * kappa).masked_fill(ent_own, -1e4).softmax(dim=1)
        cnt = pos.sum(dim=1)
        teacher = pos.float().mm(ent_p) / cnt.clamp(min=1)[:, None]
    kl = (torch.xlogy(teacher, teacher) - teacher * student).sum(dim=1)
    return kl, cnt > 0


class XBMSceneProfileLoss(XBMMultiPosLoss):
    """XBMMultiPosLoss whose entries also carry their frame's scene cluster, plus the relational profile KD on the same queue
    snapshot (teacher entries = the anchor's identity in another frame of another cluster); forward returns (parent's, {name: term})."""

    def __init__(self, num_features, num_pids, size, scalar, dtype):
        super(XBMSceneProfileLoss, self).__init__(num_features, num_pids, size, scalar, dtype)
        self.register_buffer("clusters", torch.full((size,), -1, dtype=torch.long), persistent=False)
        # KD ramp in [0, 1], set per iteration by train.py; `active` still gates it.
        self.register_buffer("kd_ramp", torch.zeros((), dtype=torch.float32), persistent=False)
        # [steps, kd anchors, kd sum]: accumulated without host syncs.
        self.register_buffer("kd_stats", torch.zeros(3, dtype=torch.float64), persistent=False)

    def forward(self, inputs, roi_label, frame_ids, box_clusters, lut, exact=None):
        label = torch.cat(roi_label) - 1
        inds = (label >= 0) & (label < self.num_pids)
        # xbm_exact_memory: the loose-row anchors of the multi-positive term; the queue then takes the exact rows' clusters.
        write = inds if exact is None else inds & exact
        if exact is not None:
            inds = inds & ~exact
        x, y, f, c = inputs[inds], label[inds], frame_ids[inds], box_clusters[inds]
        filled = (self.pids >= 0)[None, :]
        same_pid = y[:, None] == self.pids[None, :]
        # Another frame is required explicitly: a frame's cluster may change between epochs (random flip of the scene code).
        cross_pos = same_pid & (f[:, None] != self.frames[None, :]) & (c[:, None] != self.clusters[None, :]) & filled
        stats = torch.zeros(3, dtype=torch.float64, device=x.device)
        stats[0] = 1
        # Scored before the parent's enqueue, i.e. against the same queue the multi-positive term sees.
        per_anchor, ok = relational_profile_kd(x, y, lut, self.feats, self.pids, cross_pos, self.scalar)
        loss = (per_anchor * ok).sum() / ok.sum().clamp(min=1)
        stats[1], stats[2] = ok.sum(), loss.detach()
        self.kd_stats += stats
        self.step_clusters = box_clusters[write]
        return super(XBMSceneProfileLoss, self).forward(inputs, roi_label, frame_ids, exact), \
            {'loss_box_reid_profile_kd': loss * self.active * self.kd_ramp}

    @torch.no_grad()
    def _enqueue(self, x, y, f):
        # Same (identity, frame) keys and slots as the parent's write; every box of one frame shares its cluster.
        key, inv = torch.unique(f * self.num_pids + y, return_inverse=True)
        slots = (self.header + torch.arange(key.numel(), device=x.device)) % self.size
        self.clusters[slots] = torch.zeros_like(key).scatter_(0, inv, self.step_clusters)
        super(XBMSceneProfileLoss, self)._enqueue(x, y, f)

    def describe_kd(self):
        """Epoch-line text of kd_stats, which it then resets."""
        s = self.kd_stats.tolist()
        self.kd_stats.zero_()
        return (f'scene profile kd: steps {s[0]:.0f}, kd anchors {s[1]:.0f}, mean kd term {s[2] / max(s[0], 1):.6f}, '
                f'kd ramp {float(self.kd_ramp):.4f}, active {float(self.active):.0f}')


class XBMSceneProfileLambdaAPLoss(XBMSceneProfileLoss, XBMLambdaAPLoss):
    """Scene-cluster profile KD and LambdaAP together (MRO: KD term, LambdaAP term, multi-positive term, all before the one enqueue);
    forward returns (multi-positive, {loss name: term}) with the LambdaAP term under loss_box_reid_xbm_lambda_ap."""

    def forward(self, inputs, roi_label, frame_ids, box_clusters, lut, exact=None):
        (loss, loss_lambda_ap), extra = super().forward(inputs, roi_label, frame_ids, box_clusters, lut, exact)
        return loss, dict(extra, loss_box_reid_xbm_lambda_ap=loss_lambda_ap)
