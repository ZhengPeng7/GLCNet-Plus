# <p align=center>`Global-Local Context Network for Person Search`</p>

This repo is the official implementation of "[**Global-Local Context Network for Person Search**](https://arxiv.org/pdf/2112.02500.pdf)" (___ICASSP 2023___).

> **Authors:**
> [Jie Qin](https://scholar.google.com/citations?user=mhPGcuwAAAAJ),
> [Peng Zheng](https://scholar.google.com/citations?user=TZRzWOsAAAAJ),
> [Yichao Yan](https://scholar.google.com/citations?user=ZPHMMRkAAAAJ),
> [Quan Rong](https://ieeexplore.ieee.org/author/37086038231),
> [Xiaogang Cheng](https://scholar.google.se/citations?user=y6SrwJgAAAAJ), &
> [Bingbing Ni](https://scholar.google.com/citations?user=eUbmKwYAAAAJ).

[[arXiv](https://arxiv.org/pdf/2112.02500.pdf)] [[code](https://github.com/ZhengPeng7/GLCNet)] [[stuff](https://drive.google.com/drive/folders/1wbq5jptOGxXDE0ze1tAMdcvXEaE1Wybt)]

[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/global-local-context-network-for-person/person-search-on-cuhk-sysu)](https://paperswithcode.com/sota/person-search-on-cuhk-sysu?p=global-local-context-network-for-person) [![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/global-local-context-network-for-person/person-search-on-prw)](https://paperswithcode.com/sota/person-search-on-prw?p=global-local-context-network-for-person)

+ Abstract:

    Person search aims to jointly localize and identify a query person from natural, uncropped images, which has been actively studied over the past few years. In this paper, we delve into the rich context information globally and locally surrounding the target person, which we refer to as scene and group context, respectively. Unlike previous works that treat the two types of context individually, we exploit them in a unified global-local context network (GLCNet) with the intuitive aim of feature enhancement. Specifically, re-ID embeddings and context features are simultaneously learned in a multi-stage fashion, ultimately leading to enhanced, discriminative features for person search. We conduct the experiments on two person search benchmarks (i.e., CUHK-SYSU and PRW) as well as extend our approach to a more challenging setting (i.e., character search on MovieNet). Extensive experimental results demonstrate the consistent improvement of the proposed GLCNet over the state-of-the-art methods on all three datasets. Our source codes, pre-trained models, and the new dataset are publicly available at: [this https URL](https://github.com/ZhengPeng7/GLCNet).

+ Overall architecture of our GLCNet:


### Performance

|                      Datasets                       | CUHK-SYSU | CUHK-SYSU |   PRW    |   PRW    |
| :-------------------------------------------------: | :-------: | :-------: | :------: | :------: |
|                     **Methods**                     |    mAP    |   top-1   |   mAP    |  top-1   |
| [OIM](https://github.com/serend1p1ty/person_search) |   75.5    |   78.7    |   21.3   |   49.4   |
|     [NAE+](https://github.com/DeanChan/NAE4PS)      |   92.1    |   92.9    |   44.0   |   81.1   |
|                        TCTS                         |   93.9    |   95.1    |   46.8   |   87.5   |
|   [AlignPS+](https://github.com/daodaofr/AlignPS)   |   94.0    |   94.5    |   46.1   |   82.1   |
|   [SeqNet](https://github.com/serend1p1ty/SeqNet)   |   93.8    |   94.6    |   46.7   |   83.4   |
|                     SeqNet+CBGM                     |   94.8    |   95.7    |   47.6   |   87.6   |
|                       GLCNet                        |   95.5    |   96.1    |   46.7   |   84.9   |
|                     GLCNet+CBGM                     | **95.8**  | **96.2**  | **47.8** | **87.8** |

+ Different gallery size on CUHK-SYSU:


+ Qualitative Results:


### Env

```
conda create -n glc python=3.10 -y && conda activate glc
pip install -r requirements.txt
```

### Data
Find all relevant data on [my google-drive folder](https://drive.google.com/drive/u/0/folders/1bEd_NAzdP6xCrldQBcKOHkCvkupNy0ix) and MovieNet-PS on [its HF dataset page](https://huggingface.co/datasets/ZhengPeng7/MovieNet-PS).
`sys_home_dir` (the root path of all projects) and `data_root_dir` (the person-search dataset root under it) are auto-selected in `configs/config.py` from small per-platform lists — extend them with your own root if needed. Datasets are read from `data_root_dir/(cuhk_sysu, prw, MovieNet-PS)` (`sys_home_dir/datasets/ps` when the code sits under `/workspace`, `sys_home_dir/datasets/others/ps` otherwise) and backbone weights from `sys_home_dir/weights/cv/`.

### Config

There is no YACS or yaml config. All settings live in plain-Python files under `configs/`: `task.py` (dataset selection, per-task LUT/CQ/epochs/input size), `model.py` (backbone, multi-part, NAE, RPN/ROI, backbone-weight paths), `train.py` (optimizer/LR/scheduler/precision), plus `loss.py`, `data.py`, `misc.py`. They are merged into one `config` object in `configs/config.py`. Switch dataset by editing `task` in `configs/task.py`.

### Train

`bash ./scripts/train.sh GPU_IDS METHOD`

Task is read from `configs/task.py`; the run's logs and JSONL result rows go to `ckpts/METHOD_TASK/`, and the best epoch's weights (`epoch_best.pth`) are saved there only with `self.save_best_ckpt = True` in `configs/misc.py` (default `False`: the best epoch is still tracked and its row still goes to `eval_results.jsonl`). Example: `bash ./scripts/train.sh 0 exp1` (multi-GPU: `bash ./scripts/train.sh 0,1,2,3 exp1`; xbm and the profile KD on its queue are single-GPU only, so first set `self.oim_xbm_multi_pos` to `False` and `self.xbm_scene_cluster_profile_kd_weight` to `0.0` in `configs/loss.py`). The launcher refuses to start when `ckpts/METHOD_TASK/` already exists (exit 1): pick a new METHOD or move the old run directory away first.

### Eval

`bash ./scripts/eval.sh GPU_ID METHOD [best|latest|CKPT_PATH] [--cbgm] [--use_cache] [--save_cache]`

It runs as a single process on one GPU and evaluates `ckpts/METHOD_TASK/epoch_best.pth` by default (training saves it only with `save_best_ckpt = True`, see Train; CBGM evaluations need it too), without CBGM (`--cbgm` turns it on). Flags are read from the 4th argument on, so name the checkpoint first, e.g. `bash ./scripts/eval.sh 0 exp1 best --cbgm`. The console log (`eval_best.log` for the defaults, `eval_best_cbgm.log` with `--cbgm`) and the JSONL result row (`eval_results.jsonl`) are written next to the evaluated checkpoint. To evaluate a checkpoint directly: `python eval.py --ckpt path/to/epoch_best.pth` (add `--cbgm` for the CBGM algorithm).

### Inference

`bash ./scripts/infer.sh GPU_ID METHOD|CKPT_PATH [QUERY_IMG] [QUERY_BOX] [GALLERY] [OUT_DIR]`

It wraps `demo.py` and runs on one GPU. A checkpoint path is used as given; a METHOD resolves to `ckpts/METHOD_TASK/epoch_best.pth` (else the latest `epoch_*.pth`; training writes `epoch_best.pth` only with `save_best_ckpt = True`, and `demo.py --ckpt` needs such a file too). QUERY_BOX is `x1,y1,x2,y2` and GALLERY a directory or glob pattern; by default it runs on the bundled `demo_imgs/` (`query.jpg` with box `0,0,466,943`, gallery `gallery-*.jpg`) and writes result images to `e_preds/`. Example: `bash ./scripts/infer.sh 0 exp1 my/q.jpg 10,20,120,400 my/gallery`. The paper's ResNet-50 model (`ICASSP-archive` branch) runs at **10.3 fps** on a single Tesla V100 GPU with batch_size 3; this is not the speed of the current DINOv3 default.

### Weights
You can download our well-trained models -- cuhk_957.pth and prw_469.pth from [my google-drive folder for GLCNet](https://drive.google.com/drive/folders/1wbq5jptOGxXDE0ze1tAMdcvXEaE1Wybt).
These weights and the GLCNet numbers in the Performance table come from the paper's code, kept on the [ICASSP-archive](https://github.com/ZhengPeng7/GLCNet/tree/ICASSP-archive) branch; use that branch to reproduce the paper, since `main` has been extended beyond it (e.g. DINOv3 is now the default backbone).

### MovieNet-PS
Download the whole MovieNet-PS dataset from [its HF dataset page](https://huggingface.co/datasets/ZhengPeng7/MovieNet-PS) or [BaiduDisk](https://pan.baidu.com/s/1MXxbuEQ9F5Y220t-Kw6cJg?pwd=PSWD) (~25GB, with frames and annotations).
To extend person search framework to a more challenging setting, i.e., movies. We borrow the character detection and ID annotations from the [MovieNet](http://movienet.site/) dataset to organize MovieNet-PS, and set different levels of training set and different gallery size same as CUHK-SYSU. MovieNet-PS is saved exactly the same format and structure as CUHK-SYSU, which could be of great convenience to further research and experiments. BTW, you can also download all the movie frames in MovieNet on their official website.


### Acknowledgement

Thanks to the solid codebase from [SeqNet](https://github.com/serend1p1ty/SeqNet).

### Citation

```bibtex
@article{zheng2021glcnet,
  title={Global-local context network for person search},
  author={Zheng, Peng and Qin, Jie and Yan, Yichao and Liao, Shengcai and Ni, Bingbing and Cheng, Xiaogang and Shao, Ling},
  journal={arXiv preprint arXiv:2112.02500},
  volume={8},
  year={2021}
}

@inproceedings{qin2023movienet,
  title={MovieNet-PS: a large-scale person search dataset in the wild},
  author={Qin, Jie and Zheng, Peng and Yan, Yichao and Quan, Rong and Cheng, Xiaogang and Ni, Bingbing},
  booktitle={IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={1--5},
  year={2023},
  organization={IEEE}
}
```
