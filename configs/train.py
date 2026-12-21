class ConfigTrain:
    def __init__(self, base) -> None:
        # Faster-training settings
        self.precisionHigh = True
        self.mixed_precision = ['bf16', 'fp16', 'no'][0]
        self.torch_compile = False  # torch.compile the training model; eval and saved weights use the eager module

        # Training processes, one per GPU: scripts/train.sh refuses a GPU list of another length,
        # train.py fails unless exactly this many were started.
        self.train_num_processes = 1

        # Learning rate settings. lr scales linearly with the per-process batch_size_train; the number of training processes does not change it.
        self.lr = 3e-3 * (base.batch_size_train / 3)
        self.clip_gradients_global_norm = 200.0  # max global L2 norm of all gradients; 0 = no clipping

        # Warmup settings
        self.warmup_enabled = True
        self.warmup_epochs = 1

        # MultiStepLR settings (multistep_milestones is defined per-task in task.py)
        self.multistep_gamma = 0.1

        # SGD optimizer settings
        self.sgd_momentum = 0.9
        self.sgd_weight_decay = 0.0005
        self.sgd_nesterov = True
