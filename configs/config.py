import hashlib
import os

from .task import ConfigTask
from .data import ConfigData
from .model import ConfigModel
from .train import ConfigTrain
from .loss import ConfigLoss
from .misc import ConfigMisc


class Config:
    def __init__(self) -> None:
        # Main active settings
        self.batch_size_train = 3

        # PATH settings — auto-detect platform by file path (runpod=/workspace, else H cluster).
        platform = 'runpod' if os.path.abspath(__file__).startswith('/workspace') else 'H'
        platform_index = ['runpod', 'H'].index(platform)
        self.sys_home_dir = [
            '/workspace',
            '/mnt/shared-storage-gpfs2/single-cell/zhengpeng',
        ][platform_index]
        # Person-search datasets sit under different sub-dirs on the two platforms.
        self.data_root_dir = os.path.join(self.sys_home_dir, [
            'datasets/ps',
            'datasets/others/ps',
        ][platform_index])

        # Import sub-configs
        for sub_cfg_cls in (ConfigTask, ConfigData, ConfigModel, ConfigTrain, ConfigLoss, ConfigMisc):
            sub_cfg = sub_cfg_cls(self)
            for k, v in sub_cfg.__dict__.items():
                setattr(self, k, v)

        # Fingerprint of every resolved setting, recorded with each result row so a reported
        # number can always be traced back to the exact configuration that produced it.
        # Set last, so it never covers itself.
        self.digest = self._digest()

    # Excluded: machine-identity keys (absolute paths differing per platform), output-only switches (what a run
    # writes, never what it computes) and the CPU budget, so one semantic configuration yields one digest on every machine.
    # Also dataset_settings (read through the flat keys and task) and the evaluation gallery sizes (which readings a run reports).
    _DIGEST_EXCLUDE = {'sys_home_dir', 'data_root_dir', 'data_root', 'weights_root_dir', 'weights', 'output_dir',
                       'tf_board', 'save_best_ckpt', 'results_log_enabled', 'vis_dump_enabled', 'vis_dump_top_k', 'disp_period',
                       'cpu_cores', 'dataset_settings', 'eval_gallery_sizes', 'eval_gallery_size'}

    def _digest(self):
        return hashlib.sha1(
            repr(sorted((k, repr(v)) for k, v in self.__dict__.items()
                        if k not in self._DIGEST_EXCLUDE)).encode()
        ).hexdigest()[:12]


config = Config()
