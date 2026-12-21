import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import autograd, nn
from configs import config


class OIM(autograd.Function):
    """Projects features against the [lut; cq] memory-bank snapshot. The bank UPDATE lives in
    OIMLoss._update_banks (not here); this Function only carries the autocast-disabled fp32 matmul
    and its gradient. `lut_cq` is a cat() snapshot, so the post-loss in-place bank update never
    corrupts the operand saved for grad_inputs (keeps the gradient identical to the pre-update bank)."""
    @staticmethod
    def forward(ctx, inputs, lut_cq):
        # Only lut_cq is needed for grad_inputs; saving inputs would keep an extra activation alive.
        ctx.save_for_backward(lut_cq)
        # Autocast off: under an active autocast, mm() would recast the .float() operands back to bf16, and
        # cross_entropy needs fp32 logits.
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            return inputs.float().mm(lut_cq.float().t())

    @staticmethod
    def backward(ctx, grad_outputs):
        lut_cq, = ctx.saved_tensors
        grad_inputs = None
        if ctx.needs_input_grad[0]:
            # fp32 mm for accuracy; autograd casts the returned grad to the input's dtype downstream.
            grad_inputs = grad_outputs.float().mm(lut_cq.float())
        return grad_inputs, None


def memory_dtype():
    """dtype of the OIM and xbm memories: the training precision (configs/train.py mixed_precision)."""
    if config.mixed_precision == 'bf16':
        return torch.bfloat16
    elif config.mixed_precision == 'fp16':
        return torch.float16
    return torch.float32


class OIMLoss(nn.Module):
    def __init__(self, num_features, num_pids, num_cq_size, oim_momentum, oim_scalar):
        super(OIMLoss, self).__init__()
        self.num_features = num_features
        self.num_pids = num_pids
        self.num_unlabeled = num_cq_size
        self.momentum = oim_momentum
        self.oim_scalar = oim_scalar
        self.model_dtype = memory_dtype()

        self.register_buffer("lut", torch.zeros(self.num_pids, self.num_features, dtype=self.model_dtype))
        self.register_buffer("cq", torch.zeros(self.num_unlabeled, self.num_features, dtype=self.model_dtype))
        # header_cq: circular-queue write pointer. Stays consistent across DDP ranks because every
        # rank applies the IDENTICAL all-gathered bank update in _update_banks (not via broadcast_buffers).
        self.register_buffer("header_cq", torch.zeros((), dtype=torch.long))
        self.ignore_index = 5554

    def _update_banks(self, inputs, label):
        """Update lut (labeled momentum) and, if it has rows, cq (unlabeled circular queue) from this step's samples.
        Under DDP every rank all-gathers all ranks' (features, labels) and applies the SAME global
        update, so all bank copies stay byte-identical across ranks (broadcast_buffers then unneeded);
        single-GPU is a pure passthrough. Runs under no_grad AFTER the projection snapshot, so it never
        affects grad_inputs (which is computed from the pre-update [lut; cq] snapshot)."""
        with torch.no_grad():
            x_all = inputs.detach()
            y_all = label.detach()
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                ws = dist.get_world_size()
                # variable per-rank sample counts -> gather sizes, pad to max, all_gather, slice back
                n = torch.tensor([x_all.size(0)], device=x_all.device)
                ns = [torch.zeros_like(n) for _ in range(ws)]
                dist.all_gather(ns, n)
                sizes = [int(s.item()) for s in ns]
                m = max(max(sizes), 1)
                xp = x_all.new_zeros(m, self.num_features)
                xp[: x_all.size(0)] = x_all
                yp = y_all.new_full((m,), -1)
                yp[: y_all.size(0)] = y_all
                xs = [torch.zeros_like(xp) for _ in range(ws)]
                ys = [torch.zeros_like(yp) for _ in range(ws)]
                dist.all_gather(xs, xp)
                dist.all_gather(ys, yp)
                # canonical rank order; strip padding via per-rank size
                x_all = torch.cat([xs[r][: sizes[r]] for r in range(ws)], dim=0)
                y_all = torch.cat([ys[r][: sizes[r]] for r in range(ws)], dim=0)
            # Host-side labels: a CUDA 0-dim `y` would force one GPU->CPU sync per sample below.
            for x, y in zip(x_all, y_all.tolist()):
                if y < self.num_pids:
                    # Compute in float32 for numerical stability with bf16/fp16
                    v = self.momentum * self.lut[y].float() + (1.0 - self.momentum) * x.float()
                    # Use larger clamp value (1e-4) for bf16 stability
                    self.lut[y] = (v / v.norm().clamp(min=1e-4)).to(self.lut.dtype)
                elif self.num_unlabeled > 0:  # cq_size 0: no unlabeled queue; unlabeled boxes only enter the cross-entropy as ignore_index
                    h = int(self.header_cq)
                    self.cq[h] = x.to(self.cq.dtype)
                    self.header_cq.fill_((h + 1) % self.num_unlabeled)

    def forward(self, inputs, roi_label):
        """{name: loss} of the OIM-memory rows on in config.loss_weights, all from one [lut; cq] snapshot, then one bank update."""
        # merge into one batch, background label = 0
        targets = torch.cat(roi_label)
        label = targets - 1  # background label = -1

        inds = label >= 0
        label = label[inds]
        inputs = inputs[inds]

        # snapshot the memory bank (cat -> new tensor); the post-loss in-place update below leaves it untouched
        lut_cq = torch.cat([self.lut, self.cq], dim=0)
        projected = OIM.apply(inputs, lut_cq)
        projected *= self.oim_scalar

        losses = {}
        if config.loss_weights['loss_box_reid']:
            # A zero loss when no target counts: cross_entropy returns nan then (https://github.com/pytorch/pytorch/issues/50224),
            # and label.min() / max() would fail on an empty label (all-background batch).
            if label.numel() == 0 or (label.min() == label.max() and label.max() == self.ignore_index):
                loss_oim = projected.sum() * 0.0
            else:
                # Cast to float32 for numerical stability with bf16/fp16
                loss_oim = F.cross_entropy(projected.float(), label, ignore_index=self.ignore_index)
            losses['loss_box_reid'] = loss_oim
        if config.loss_weights['loss_box_reid_cosface']:
            losses['loss_box_reid_cosface'] = self.cosface(projected, label)

        # update the memory banks (DDP-synced via all-gather) AFTER the projection/loss
        self._update_banks(inputs, label)
        return losses

    def cosface(self, projected, label):
        """CosFace: the OIM cross-entropy with each labeled row's own-identity logit lowered by oim_scalar * reid_cosface_margin;
        unlabeled rows (ignore_index) add no term. Out of place: `projected` also feeds loss_box_reid."""
        own = (label < self.num_pids).nonzero().squeeze(1)
        if own.numel() == 0:
            return projected.sum() * 0.0
        margin = torch.zeros_like(projected)
        margin[own, label[own]] = self.oim_scalar * config.reid_cosface_margin
        return F.cross_entropy((projected - margin).float(), label, ignore_index=self.ignore_index)
