

class ConfigData:
    def __init__(self, base) -> None:
        # Input image settings (min_size, max_size are defined per-task in task.py)

        # Person id of the unlabeled people in every dataset: their boxes are detection targets but stay out of
        # labeled-identity matching and the OIM lookup table.
        self.unlabeled_pid = 5555

        # Batch size (batch_size_train: shared default in configs/config.py, per-dataset value in configs/task.py)
        self.batch_size_test = 1

        # DataLoader settings
        self.num_workers_train = min(base.batch_size_train, 8)
        self.num_workers_test = 4  # Prefetch data while GPU is processing
