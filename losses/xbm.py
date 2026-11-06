import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from losses.oim import OIM


class XBMMultiPosLoss(nn.Module):
    """Cross-batch memory of per-(identity, frame) mean embeddings (XBM) with a SupCon-style multi-positive loss:
    each labeled box is scored against the queue and pulled to every entry of its identity from another frame."""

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

    def forward(self, inputs, roi_label, frame_ids):
        label = torch.cat(roi_label) - 1  # background -1, labeled 0..num_pids-1, unlabeled >= num_pids
        inds = (label >= 0) & (label < self.num_pids)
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

        self._enqueue(x, y, f)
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
