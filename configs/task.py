import os


class ConfigTask:
    def __init__(self, base) -> None:
        # Task and dataset selection
        self.task = ['CUHK-SYSU', 'PRW', 'MVN'][1]

        # Dataset-specific settings
        self.dataset_settings = {
            'CUHK-SYSU': {
                'data_dir': 'cuhk_sysu',
                'lut_size': 5532,
                'cq_size': 5000,
                'max_epochs': 12,
                'multistep_milestones': [8],
                'eval_start_epoch': 8,
                # Evaluation gallery sizes (TestG<N>.mat; -1 = whole gallery): the first is the main reading (row field
                # gallery_size, best-epoch choice), the rest add row keys mAP_gs<N> / top1_gs<N>.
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
            },
            'MVN': {
                'data_dir': 'MovieNet-PS',
                'lut_size': 3087,
                'cq_size': 3000,
                'max_epochs': 30,
                'multistep_milestones': [20],
                'eval_start_epoch': 20,
                'min_size': 900,
                'max_size': 1500,
                # As on CUHK-SYSU but without -1; the gallery images are the union of each size's pool_<N>.mat.
                'gallery_sizes': (2000,),
            },
        }

        # MovieNet-PS specific settings
        self.mvn_train_appN = [10, 30, 50, 70, 100][0]

        # Get current task settings
        task_cfg = self.dataset_settings[self.task]
        self.lut_size = task_cfg['lut_size']
        self.cq_size = task_cfg['cq_size']
        self.max_epochs = task_cfg['max_epochs']
        self.multistep_milestones = task_cfg['multistep_milestones']
        # First training-time eval epoch, required per dataset; -N = the last N epochs (all of them when N >= max_epochs).
        # train.py still evaluates at least the last 4 epochs and, on MVN, every 5th epoch.
        start = task_cfg['eval_start_epoch']
        assert start != 0, 'eval_start_epoch: use a positive epoch, or -N for the last N epochs'
        self.eval_start_epoch = start if start > 0 else self.max_epochs + start + 1
        self.input_min_size = task_cfg.get('min_size', 900)
        self.input_max_size = task_cfg.get('max_size', 1500)
        self.eval_gallery_sizes = tuple(task_cfg.get('gallery_sizes', ()))
        self.eval_gallery_size = self.eval_gallery_sizes[0] if self.eval_gallery_sizes else None
        assert bool(self.eval_gallery_sizes) == (self.task != 'PRW') and len(set(self.eval_gallery_sizes)) == len(self.eval_gallery_sizes) \
            and set(self.eval_gallery_sizes) <= {'CUHK-SYSU': {-1, 50, 100, 500, 1000, 2000, 4000}, 'PRW': set(), 'MVN': {2000, 4000, 10000}}[self.task], \
            f'gallery_sizes {self.eval_gallery_sizes}: one or more distinct sizes with a protocol file (none on PRW)'
        self.output_dir = 'ckpts/tmp'  # Default, overridden by --ckpt_dir

        # Tag identifying the evaluation protocol variant, used in result filenames so two
        # evaluations of the same checkpoint under different protocols cannot overwrite
        # each other. MVN sweeps appearance-N and gallery size, so both belong in the tag.
        self.eval_tag = {
            'CUHK-SYSU': 'cuhk',
            'PRW': 'prw',
            'MVN': 'mvn-appN_{}-GS_{}'.format(self.mvn_train_appN, self.eval_gallery_size),
        }[self.task]

        # Data paths
        self.data_root = os.path.join(base.data_root_dir, task_cfg['data_dir'])
