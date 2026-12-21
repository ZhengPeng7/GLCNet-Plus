import os


class ConfigTask:
    def __init__(self, base) -> None:
        # Task and dataset selection
        self.task = ['CUHK-SYSU', 'PRW', 'MVN'][1]

        # Dataset-specific settings; any entry may set 'size': (width, height), a fixed train / test input size replacing min_size / max_size.
        # cq_size: rows of the OIM unlabeled circular queue, used only with oim_unlabeled_circular_queue on (configs/loss.py).
        self.dataset_settings = {
            'CUHK-SYSU': {
                'data_dir': 'cuhk_sysu',
                'lut_size': 5532,
                'cq_size': 5000,
                'max_epochs': 12,
                'multistep_milestones': [8],
                'eval_start_epoch': 8,
                'batch_size_train': 3,
                'min_size': 900,
                'max_size': 1500,
                # 'size': (800, 800),  # fixed (width, height), replaces min_size / max_size
                # Evaluation gallery sizes (TestG<N>.mat; -1 = whole gallery): the first is the main reading (row field
                # gallery_size, best-epoch choice with eval_only_last_ckpt off), the rest add row keys mAP_gs<N> / top1_gs<N>.
                'gallery_sizes': (100, 500),
            },
            'PRW': {
                'data_dir': 'prw',
                # 483 = the actual number of distinct labeled train identities (raw ids
                # 1..478, 480..483, 932), densely remapped to 1..483 in datasets/prw.py.
                'lut_size': 483,
                'cq_size': 500,
                'max_epochs': 12,
                'multistep_milestones': [6],
                'eval_start_epoch': 8,
                'batch_size_train': 3,
                'min_size': 900,
                'max_size': 1500,
                # 'size': (1920, 1080),  # fixed (width, height), replaces min_size / max_size
            },
            'MVN': {
                'data_dir': 'MovieNet-PS',
                # 2083 = distinct labeled train identities over the five nested Train_app<N>.mat splits (2078 rows for
                # N = 10, 2081 for 30 / 50 / 70, 2083 for 100; ids are row index + 1 in datasets/mvn.py).
                'lut_size': 2083,
                'cq_size': 2000,
                'max_epochs': 10,
                'multistep_milestones': [7],
                'eval_start_epoch': 9,
                'batch_size_train': 5,
                'min_size': 480,
                'max_size': 1280,
                # Exactly one size per run, no -1 (asserted below); the gallery images are that size's pool_<N>.mat.
                'gallery_sizes': (2000,),
            },
        }

        # MovieNet-PS specific settings
        self.mvn_train_appN = [10, 30, 50, 70, 100][0]

        # Get current task settings
        task_cfg = self.dataset_settings[self.task]
        self.lut_size = task_cfg['lut_size']
        self.max_epochs = task_cfg['max_epochs']
        self.multistep_milestones = task_cfg['multistep_milestones']
        # First training-time eval epoch with eval_only_last_ckpt off (configs/misc.py), required per dataset; -N = the last N
        # epochs (all when N >= max_epochs). train.py always evaluates the last epoch, and the last 4 when the start lies beyond max_epochs.
        start = task_cfg['eval_start_epoch']
        assert start != 0, 'eval_start_epoch: use a positive epoch, or -N for the last N epochs'
        self.eval_start_epoch = start if start > 0 else self.max_epochs + start + 1
        # A dataset's own entry overrides the shared defaults: batch size (configs/config.py), input sizes (900 / 1500).
        self.batch_size_train = task_cfg.get('batch_size_train', base.batch_size_train)
        self.input_min_size = task_cfg.get('min_size', 900)
        self.input_max_size = task_cfg.get('max_size', 1500)
        # The entry's 'size' (width, height), passed to the input transform as fixed_size (then min / max size are unused); None = off.
        self.input_fixed_size = tuple(task_cfg['size']) if 'size' in task_cfg else None
        assert self.input_fixed_size is None or (len(self.input_fixed_size) == 2 and all(type(v) is int and v > 0 for v in self.input_fixed_size)), \
            f"size {task_cfg.get('size')}: (width, height), two positive ints"
        self.eval_gallery_sizes = tuple(task_cfg.get('gallery_sizes', ()))
        self.eval_gallery_size = self.eval_gallery_sizes[0] if self.eval_gallery_sizes else None
        assert bool(self.eval_gallery_sizes) == (self.task != 'PRW') and len(set(self.eval_gallery_sizes)) == len(self.eval_gallery_sizes) \
            and set(self.eval_gallery_sizes) <= {'CUHK-SYSU': {-1, 50, 100, 500, 1000, 2000, 4000}, 'PRW': set(), 'MVN': {2000, 4000, 10000}}[self.task], \
            f'gallery_sizes {self.eval_gallery_sizes}: one or more distinct sizes with a protocol file (none on PRW)'
        # Each MovieNet-PS TestG<N>.mat lists its own 1,000 queries, so one evaluation cannot serve two sizes.
        assert self.task != 'MVN' or len(self.eval_gallery_sizes) == 1, \
            f"gallery_sizes {self.eval_gallery_sizes}: MovieNet-PS takes exactly one size per run; evaluate each other size " \
            "in its own evaluation-only run with dataset_settings['MVN']['gallery_sizes'] = (N,)"
        self.output_dir = 'ckpts/tmp'  # Default, overridden by --ckpt_dir

        # Evaluation-protocol tag in result file names, so that evaluations of one checkpoint under different protocols
        # never overwrite each other; MovieNet-PS varies the training split N and the gallery size, so both are in it.
        self.eval_tag = {
            'CUHK-SYSU': 'cuhk',
            'PRW': 'prw',
            'MVN': 'mvn-appN_{}-GS_{}'.format(self.mvn_train_appN, self.eval_gallery_size),
        }[self.task]

        # Data paths
        self.data_root = os.path.join(base.data_root_dir, task_cfg['data_dir'])
