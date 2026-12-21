import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from configs import config
from losses.oim import OIM


class XBMLoss(nn.Module):
    """Cross-batch memory (XBM) of per-(identity, frame) mean embeddings and its loss_weights rows, scored before this step's enqueue:
    multi-positive softmax (each labeled box pulled to every entry of its identity from another frame), LambdaRank for AP, hardest-pair
    triplet. With exact (xbm_exact_memory), only the labeled GT rows are enqueued and only the labeled non-GT rows are anchors."""

    def __init__(self, num_features, num_pids, size, scalar, dtype):
        super(XBMLoss, self).__init__()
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
        """{name: loss * gate} of the xbm-queue rows on in config.loss_weights; enqueues this step's entries either way."""
        w = config.loss_weights
        # Scored before multi_pos_and_enqueue writes this step's entries, i.e. against the queue the multi-positive term sees.
        lambda_ap = self.lambda_ap(inputs, roi_label, frame_ids, exact) if w['loss_box_reid_xbm_lambda_ap'] else None
        triplet = self.triplet(inputs, roi_label, frame_ids, exact) if w['loss_box_reid_xbm_triplet'] else None
        multi_pos = self.multi_pos_and_enqueue(inputs, roi_label, frame_ids, exact)
        terms = {'loss_box_reid_xbm': multi_pos, 'loss_box_reid_xbm_lambda_ap': lambda_ap, 'loss_box_reid_xbm_triplet': triplet}
        return {k: v * self.active for k, v in terms.items() if v is not None}

    def multi_pos_and_enqueue(self, inputs, roi_label, frame_ids, exact):
        """The multi-positive loss (None when its row is 0), then this step's enqueue."""
        label = torch.cat(roi_label) - 1  # background -1, labeled 0..num_pids-1, unlabeled >= num_pids
        inds = (label >= 0) & (label < self.num_pids)
        if exact is not None:
            # xbm_exact_memory: entries from the GT (exact) rows, anchors = the loose rows (retrieval's detection-vs-GT pairing).
            write, inds = inds & exact, inds & ~exact
        x, y, f = inputs[inds], label[inds], frame_ids[inds]
        loss = self.multi_pos(x, y, f) if config.loss_weights['loss_box_reid_xbm'] else None

        if exact is None:
            self._enqueue(x, y, f)
        else:
            self._enqueue(inputs[write], label[write], frame_ids[write])
        return loss

    def multi_pos(self, x, y, f):
        """SupCon-style multi-positive loss of the anchors x (identities y, frames f) against the queue."""
        # fp32 logits against a clone, so the in-place enqueue after it never touches the operand saved for backward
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
        return (loss_per_anchor * has_pos).sum() / has_pos.sum().clamp(min=1)

    def anchors(self, inputs, roi_label, frame_ids, exact):
        """The multi-positive term's anchors, for the other rows: labeled boxes (with exact, the loose ones), identities, frames."""
        label = torch.cat(roi_label) - 1
        inds = (label >= 0) & (label < self.num_pids)
        if exact is not None:
            inds = inds & ~exact  # xbm_exact_memory: the same loose-row anchors as the multi-positive term
        return inputs[inds], label[inds], frame_ids[inds]

    def lambda_ap(self, inputs, roi_label, frame_ids, exact):
        """LambdaRank loss for AP of the anchors on the queue (kappa = the OIM scalar)."""
        x, y, f = self.anchors(inputs, roi_label, frame_ids, exact)
        pos, neg = queue_pos_neg(self.pids, self.frames, y, f)
        per_anchor = lambda_ap_pair_loss(OIM.apply(x, self.feats.clone()), pos, neg, self.scalar)
        has_pos = pos.any(dim=1)
        return (per_anchor * has_pos).sum() / has_pos.sum().clamp(min=1)

    def triplet(self, inputs, roi_label, frame_ids, exact):
        """Hardest-pair triplet of the anchors on the queue: mean of max(0, margin + hardest negative - hardest positive cosine)
        over the anchors with both a positive and a negative entry (margin = reid_triplet_margin)."""
        x, y, f = self.anchors(inputs, roi_label, frame_ids, exact)
        pos, neg = queue_pos_neg(self.pids, self.frames, y, f)
        s = OIM.apply(x, self.feats.clone())
        # Finite fills outside each set (cosines lie in [-1, 1]), so no inf enters the arithmetic.
        hardest_pos = s.masked_fill(~pos, 2.0).amin(dim=1)
        hardest_neg = s.masked_fill(~neg, -2.0).amax(dim=1)
        has = pos.any(dim=1) & neg.any(dim=1)
        loss = F.relu(config.reid_triplet_margin + hardest_neg - hardest_pos)
        return (loss * has).sum() / has.sum().clamp(min=1)

    @torch.no_grad()
    def _enqueue(self, x, y, f):
        """FIFO-writes one entry per (identity, frame) of this step: the L2-normalised mean of its boxes' embeddings. With several
        processes every rank writes all ranks' entries in rank order, so the queue copies stay bit-identical across ranks."""
        key, inv = torch.unique(f * self.num_pids + y, return_inverse=True)
        sums = torch.zeros(key.numel(), x.size(1), dtype=torch.float32, device=x.device).index_add_(0, inv, x.float())
        entries = F.normalize(sums, dim=1)
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            entries, key = gather_entries(entries, key)
        slots = (self.header + torch.arange(key.numel(), device=x.device)) % self.size
        self.feats[slots] = entries.to(self.feats.dtype)
        self.pids[slots] = key % self.num_pids
        self.frames[slots] = key // self.num_pids
        self.header.copy_((self.header + key.numel()) % self.size)


def gather_entries(entries, key):
    """All ranks' (entries, keys) of this step, concatenated in rank order; per-rank counts differ (and may be 0), so gather the
    counts, pad to the largest, all-gather, slice back (as OIMLoss._update_banks). A key encodes (frame, identity)."""
    ws = dist.get_world_size()
    n = torch.tensor([key.numel()], device=key.device)
    ns = [torch.zeros_like(n) for _ in range(ws)]
    dist.all_gather(ns, n)
    sizes = [int(s.item()) for s in ns]
    m = max(max(sizes), 1)
    ep = entries.new_zeros(m, entries.size(1))
    ep[: entries.size(0)] = entries
    kp = key.new_full((m,), -1)
    kp[: key.numel()] = key
    es = [torch.zeros_like(ep) for _ in range(ws)]
    ks = [torch.zeros_like(kp) for _ in range(ws)]
    dist.all_gather(es, ep)
    dist.all_gather(ks, kp)
    return torch.cat([es[r][: sizes[r]] for r in range(ws)], dim=0), torch.cat([ks[r][: sizes[r]] for r in range(ws)], dim=0)


def queue_pos_neg(pids, frames, y, f):
    """Same split as XBMLoss.multi_pos: positives = the anchor's identity in another frame, negatives = filled other-identity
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
