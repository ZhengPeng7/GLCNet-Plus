from configs import config


def weigh_losses(losses):
    """{name: raw term} -> {name: fp32 term * its configs/loss.py loss_weights row} for the non-zero rows, in the order of
    `losses` (train.py sums and logs in that order); fp32, as casting back to bf16 would quantize the gradients."""
    assert set(losses) <= set(config.loss_weights), f'loss terms without a loss_weights row: {sorted(set(losses) - set(config.loss_weights))}'
    missing = [k for k, w in config.loss_weights.items() if w and k not in losses]
    assert not missing, f'loss_weights rows > 0 that the model does not compute: {missing}'
    weighted = {k: losses[k].float() * w for k, w in config.loss_weights.items() if w}
    return {k: weighted[k] for k in losses if k in weighted}
