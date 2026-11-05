class ConfigTrain:
    def __init__(self, base) -> None:
        # Faster-training settings
        self.precisionHigh = True
        self.mixed_precision = ['bf16', 'fp16', 'no'][0]
        self.torch_compile = False  # torch.compile the training model; eval and saved weights use the eager module

        # Learning rate settings. lr scales with the PER-PROCESS batch only; multi-GPU keeps it
        # unchanged (SeqNet-lineage convention) — scale by world size manually if linear scaling
        # with the effective batch is desired.
        self.lr = 3e-3 * (base.batch_size_train / 3)
        self.clip_gradients = 10.0

        # Warmup settings
        self.warmup_enabled = True
        self.warmup_epochs = 1

        # MultiStepLR settings (multistep_milestones is defined per-task in task.py)
        self.multistep_gamma = 0.1

        # SGD optimizer settings
        self.sgd_momentum = 0.9
        self.sgd_weight_decay = 0.0005
        self.sgd_nesterov = True
