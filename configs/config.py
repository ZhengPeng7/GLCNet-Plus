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
        # Shared default; a dataset's own 'batch_size_train' in configs/task.py overrides it.
        self.batch_size_train = 3

        # PATH settings: the root that holds the datasets and the pretrained weights; set it to your own.
        self.sys_home_dir = '/workspace'
        # Person-search datasets: data_root_dir/(cuhk_sysu, prw, MovieNet-PS).
        self.data_root_dir = os.path.join(self.sys_home_dir, 'datasets/ps')

        # Import sub-configs
        for sub_cfg_cls in (ConfigTask, ConfigData, ConfigModel, ConfigTrain, ConfigLoss, ConfigMisc):
            sub_cfg = sub_cfg_cls(self)
            for k, v in sub_cfg.__dict__.items():
                setattr(self, k, v)

        # Fingerprint of every resolved setting, recorded with each result row so a number traces back to its exact
        # configuration; set last, so it never covers itself.
        self.digest = self._digest()

    # Excluded: machine-identity keys (absolute paths differing per machine), output-only switches (what a run
    # writes, never what it computes), CPU budget and who evaluates: one semantic configuration yields one digest on every machine.
    # Also dataset_settings (read through the flat keys and task) and the evaluation gallery sizes (which readings a run reports).
    _DIGEST_EXCLUDE = {'sys_home_dir', 'data_root_dir', 'data_root', 'weights_root_dir', 'weights', 'output_dir',
                       'tf_board', 'save_best_ckpt', 'results_log_enabled', 'vis_dump_enabled', 'vis_dump_top_k', 'disp_period',
                       'cpu_cores', 'eval_on_all_processes', 'dataset_settings', 'eval_gallery_sizes', 'eval_gallery_size'}

    def _digest(self):
        return hashlib.sha1(
            repr(sorted((k, repr(v)) for k, v in self.__dict__.items()
                        if k not in self._DIGEST_EXCLUDE)).encode()
        ).hexdigest()[:12]


config = Config()
