<h1 align="center">GLCNet+: Contextual Person Search with Extended Identity</h1>

<div align='center'>
    <a href='https://scholar.google.com/citations?user=TZRzWOsAAAAJ' target='_blank'><strong>Peng Zheng</strong></a><sup> 1</sup>,&thinsp;
    <a href='https://scholar.google.com/citations?user=mhPGcuwAAAAJ' target='_blank'><strong>Jie Qin</strong></a><sup> 2</sup>,&thinsp;
    <a href='https://scholar.google.com/citations?user=ZPHMMRkAAAAJ' target='_blank'><strong>Yichao Yan</strong></a><sup> 3</sup>,&thinsp;
    <a href='https://scholar.google.se/citations?user=y6SrwJgAAAAJ' target='_blank'><strong>Xiaogang Cheng</strong></a><sup> 4</sup>,&thinsp;
    <a href='https://scholar.google.com/citations?user=stFCYOAAAAAJ' target='_blank'><strong>Nicu Sebe</strong></a><sup> 1</sup>
</div>

<div align='center'>
    <sup>1 </sup>University of Trento&ensp;  <sup>2 </sup>Nanjing University of Aeronautics and Astronautics&ensp;  <sup>3 </sup>Shanghai Jiao Tong University&ensp;  <sup>4 </sup>Nanjing University of Posts and Telecommunications
</div>

<br />

<!-- TODO(release): add the arXiv and Hugging Face paper badges in front of this row once the paper is public. -->
<div align="center" style="display: flex; justify-content: center; flex-wrap: wrap;">
  <a href='https://drive.google.com/drive/folders/1VzAQBTUzkQRL3RpO54QmNxStiB7Dt1ea'><img src='https://img.shields.io/badge/GDrive-Stuff-green' alt='GLCNet+ files on Google Drive'></a>&ensp;
  <a href='https://huggingface.co/collections/ZhengPeng7/glcnet-plus-6b25c7f2af7c7852ad030c6a'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20HF-Models-blue' alt='GLCNet+ models on Hugging Face'></a>&ensp;
  <a href='https://huggingface.co/spaces/ZhengPeng7/needle-in-the-crowd'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20HF-Space-blue' alt='Online demo on Hugging Face Spaces'></a>&ensp;
  <a href='https://huggingface.co/datasets/ZhengPeng7/MovieNet-PS'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20HF-MovieNet--PS-blue' alt='MovieNet-PS dataset on Hugging Face'></a>&ensp;
  <a href='https://github.com/ZhengPeng7/GLCNet'><img src='https://img.shields.io/badge/GLCNet-ICASSP%202023-lightgrey' alt='GLCNet, ICASSP 2023'></a>&ensp;
  <a href='LICENSE'><img src='https://img.shields.io/badge/License-MIT-yellow' alt='License: MIT'></a>&ensp;
  <img src='https://visitor-badge.laobi.icu/badge?page_id=ZhengPeng7.GLCNet-Plus&left_text=Visitors&left_color=%23555555&right_color=%233977dd' alt='Visitors'>&ensp;
</div>

<br />

<p align="center">
  <img src="https://drive.google.com/thumbnail?id=1wvpUf0sh-tBWVdKVka9_-ht-7SD0V5xM&sz=w1200" alt="Two person searches by GLCNet+: the query person is boxed on the left; in each gallery scene, a sliding line reveals every person the model detects and the one it matches to the query, with the matching score" width="100%" />
  <br />
  <sub>GLCNet+ (the released weights) on the <a href="https://github.com/liangzheng06/PRW-baseline">PRW</a> test set. The query person is boxed in green; the three gallery scenes of each query come from three other cameras. The sliding line reveals every person the model detects (thin boxes) and its match to the query (blue box, with the matching score).</sub>
</p>

This repo is the official implementation of "**Contextual Person Search with Extended Identity**" (GLCNet+).
<!-- TODO(release): link the paper in the sentence above once it is public. -->

Person search finds a query person in a gallery of whole, uncropped scene images: it has to detect every person and tell which one is the query. GLCNet+ is the successor of [GLCNet](https://github.com/ZhengPeng7/GLCNet) (___ICASSP 2023___). Most methods describe a person by one pooled feature of the detection box; GLCNet+ extends this identity embedding with the evidence around the box and inside it -- the scene the person is in, the people the person is with, and the body parts that one pooled feature discards -- on a frozen [DINOv3](https://github.com/facebookresearch/dinov3) backbone adapted with [LoRA](https://github.com/microsoft/LoRA). It reaches **75.9 mAP on [PRW](https://github.com/liangzheng06/PRW-baseline)**, **98.5 on [CUHK-SYSU](https://github.com/ShuangLI59/person_search)** and **61.0 on [MovieNet-PS](https://huggingface.co/datasets/ZhengPeng7/MovieNet-PS)**, against 62.0, 97.8 and 47.3 for the strongest previous methods in our comparison, without any test-time re-ranking.

> [!NOTE]
> **What is released now** is the academic side of the work: the code, and the weights and results of the paper's three benchmarks.
>
> **GLCNet+ can be tried right now**: in the browser on the [online demo](https://huggingface.co/spaces/ZhengPeng7/needle-in-the-crowd), and in a few lines of Python with [`transformers`](https://github.com/huggingface/transformers) from [Hugging Face](#load-glcnet-from-hugging-face), with no clone of this repo.
>
> **Please use the models responsibly.** Person search can find people in images and videos; make sure your use respects the privacy of the people in your data and the laws that apply to you. The benchmark datasets keep the terms of their own authors (see [Dataset preparation](#dataset-preparation)).


## Contents

- [[News]](#news-newspaper)
- [[What Is New in GLCNet+]](#what-is-new-in-glcnet)
- [[Quick Start]](#quick-start): [Hugging Face](#load-glcnet-from-hugging-face) · [A released checkpoint with this repo](#run-a-released-checkpoint-with-this-repo) · [Notebook](#inference-notebook) · [Online demo](#online-demo)
- [[Model Zoo]](#model-zoo): [Standard and lite](#standard-and-lite-models) · [General use](#models-for-general-use-in-practical-applications) · [Paper benchmarks](#models-in-the-paper-for-comparison-on-benchmarks) · [Backbone scaling](#backbone-scaling)
- [[Results]](#results): [Practical applications](#results-in-practical-applications) · [Quantitative](#quantitative-results-on-benchmarks) · [Qualitative](#qualitative-results) · [Efficiency](#efficiency)
- [[Usage]](#usage): [Environment setup](#environment-setup) · [Dataset preparation](#dataset-preparation) · [Paths and settings](#paths-and-settings) · [Run](#run)
- [[MovieNet-PS]](#movienet-ps)
- [[Repository Structure]](#repository-structure)
- [[Third-Party Creations]](#third-party-creations)
- [[Acknowledgement]](#acknowledgement)
- [[License]](#license)
- [[Citation]](#citation)
- [[Contact]](#contact)


## News :newspaper:

<!-- TODO(release): add one line per release event (paper, checkpoint bundles, general-use weights); set the date of the code release to the day this repo goes public. -->
* **`Dec 21, 2026`:**  We released the code of GLCNet+, and its checkpoints with evaluation records and training logs on [Google Drive](https://drive.google.com/drive/folders/1Y5TggxpBJWUrmtcyw2pRNx5yp-Xu6jHp).
* **`Dec 19, 2026`:**  We released the GLCNet+ models on [Hugging Face](https://huggingface.co/collections/ZhengPeng7/glcnet-plus-6b25c7f2af7c7852ad030c6a), and the online demo [Needle in the Crowd](https://huggingface.co/spaces/ZhengPeng7/needle-in-the-crowd).


## What Is New in GLCNet+

<p align="center">
  <picture><source media="(min-width: 769px) and (min-resolution: 1.5dppx), (min-width: 769px) and (-webkit-min-device-pixel-ratio: 1.5)" srcset="https://drive.google.com/thumbnail?id=1fucbIYifqdu1QR6whmRI4KzCEEVhn0eU&sz=w2000" /><img src="https://drive.google.com/thumbnail?id=1fucbIYifqdu1QR6whmRI4KzCEEVhn0eU&sz=w1000" alt="Overall architecture of GLCNet+: a frozen DINOv3-L backbone with LoRA feeds a detector, scene context, and multi-part matching, which together form the self embedding of each person; identity context supervises it during training, and group context appends two descriptors of the other people in the frame at test time, giving the extended identity that is compared between the query and every gallery person" width="100%" /></picture>
  <br />
  <sub>Overall architecture of GLCNet+ (from the paper).</sub>
</p>

GLCNet+ describes a person by an **extended identity**: the embedding of the box, extended with three kinds of evidence, and trained with a fourth module.

+ **Scene context** (where the person is): one vector per frame, appended to the embedding of every person in it.
+ **Group context** (whom the person is with): two descriptors of the other people in the frame, appended at test time, so that comparing two persons also compares their companions. It has no learnable parameters.
+ **Multi-part matching** (the detail inside the box): further pre-trained [DINOv3](https://github.com/facebookresearch/dinov3) blocks run on the tokens of each person box and give part descriptors of several granularities.
+ **Identity context** (how each identity varies): during training, the embedding is supervised against a memory of the training identities kept across training steps.

<details><summary>Component-by-component comparison of GLCNet and GLCNet+</summary>

| Component | GLCNet | GLCNet+ |
| :-- | :-- | :-- |
| Backbone | ResNet-50, trained end-to-end | [DINOv3-L](https://github.com/facebookresearch/dinov3), frozen, adapted with [LoRA](https://github.com/microsoft/LoRA) |
| Detection | [SeqNet](https://github.com/serend1p1ty/SeqNet) | a pre-trained DINOv3 block as the first-stage head |
| Scene context | convolutional encoder | kept |
| Group context | learned encoder | test-time set kernel without learnable parameters |
| Part features | - | multi-part matching |
| Embedding | [norm-aware embedding](https://github.com/dichen-cd/NAE4PS), attention | projection, L2 normalization |
| Re-ID loss | [OIM](https://github.com/ShuangLI59/person_search) | OIM, [cross-batch memory](https://github.com/msight-tech/research-xbm), λ-AP |

</details>

<details><summary>How the extended identity tells look-alikes apart</summary>

<p align="center"><picture><source media="(min-width: 769px) and (min-resolution: 1.5dppx), (min-width: 769px) and (-webkit-min-device-pixel-ratio: 1.5)" srcset="https://drive.google.com/thumbnail?id=13n6NufE9luDUo1hBs-1cfZ7DITaSMTVQ&sz=w2000" /><img src="https://drive.google.com/thumbnail?id=13n6NufE9luDUo1hBs-1cfZ7DITaSMTVQ&sz=w1000" alt="A PRW query whose look-alike, a different person in the same clothes, ranks first without group context, while the true match ranks fourth; with group context, the people around the true match, most of whom are also around the query, lift it to rank 1" width="100%" /></picture></p>

Without group context, a different person dressed like the query outranks the true match; the people around the true match, most of whom are also around the query, lift it to the top (from the paper; frames of [PRW](https://github.com/liangzheng06/PRW-baseline), cropped).

</details>

What this buys in practice (all numbers from the paper; inference and training are measured on a single RTX 5090 with bf16):

+ **Accuracy.** mAP `47.0 -> 75.9` on [PRW](https://github.com/liangzheng06/PRW-baseline), `95.6 -> 98.5` on [CUHK-SYSU](https://github.com/ShuangLI59/person_search) and `45.9 -> 61.0` on [MovieNet-PS](https://huggingface.co/datasets/ZhengPeng7/MovieNet-PS), from GLCNet to GLCNet+, with no test-time re-ranking.
+ **Training cost.** The backbone stays frozen: a full training on PRW takes about `1.9 hours` on one GPU, with `16.0 GB` of GPU memory at a batch of 3 frames (about `1.3 hours` and `9.8 GB` without LoRA).
+ **Inference.** `36.9 ms` per PRW frame at an input of about `843x1500`, with a peak GPU memory of `1.14 GB`.
+ **Several sizes.** The same model runs on other DINOv3 sizes: from DINOv3-S (20M parameters, `11.7 ms` per frame, 65.6 mAP on PRW) to DINOv3-H+ (653M parameters, 78.5 mAP); see [Backbone scaling](#backbone-scaling).


## Quick Start

#### Load GLCNet+ from Hugging Face

```python
import torch
from PIL import Image
from huggingface_hub import hf_hub_download
from transformers import AutoModel

model = AutoModel.from_pretrained('ZhengPeng7/GLCNet-Plus-PRW', trust_remote_code=True)
if torch.cuda.is_available():
    model.use_bf16_weights_for_inference()   # on the CPU, before .to('cuda'); on a CPU, leave it out
    model.to('cuda')

def example(name):   # the example images of the online demo
    path = hf_hub_download('ZhengPeng7/needle-in-the-crowd', 'examples/PRW/' + name, repo_type='space')
    return Image.open(path).convert('RGB')

query = example('c1s3_026551.jpg')
names = ['c1s4_045331.jpg', 'c2s2_009637.jpg', 'c3s2_003021.jpg', 'c4s4_037035.jpg',
         'c5s2_012730.jpg', 'c6s2_006668.jpg', 'c6s2_043118.jpg', 'c6s2_043393.jpg']
gallery = [example(name) for name in names]
for match in model.search(query, (1472, 412, 1540, 575), gallery):   # the query person: x1, y1, x2, y2 in pixels
    print(names[match['image']], [round(v) for v in match['box']], round(match['score'], 3))
```

This needs no clone of this repo: the model code and the weights come from the Hub, and the example images from the Space of the online demo. `search` returns one entry per gallery image with a person, best match first: the index of the image, the box of its person most like the query, and the matching score (higher = more alike). The models on the Hub are gathered in [this collection](https://huggingface.co/collections/ZhengPeng7/glcnet-plus-6b25c7f2af7c7852ad030c6a) and linked from the [Model Zoo](#model-zoo); the model card of each explains the other methods (`detect_people`, `embed_query`, `rank`) and how to change the input size.

Packages needed: [`torch`](https://pytorch.org), [`torchvision`](https://github.com/pytorch/vision), [`timm`](https://github.com/huggingface/pytorch-image-models) and [`transformers`](https://github.com/huggingface/transformers).

#### Run a released checkpoint with this repo

Set up the environment as in [Usage](#usage) and get a checkpoint of the [Model Zoo](#model-zoo). A checkpoint file can be written from its model on Hugging Face (this needs `transformers`); it holds the same tensors as the released file:

```python
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained('ZhengPeng7/GLCNet-Plus-PRW', trust_remote_code=True)
torch.save(model.model.state_dict(), 'GLCNet-Plus-PRW-epoch_12.pth')
```

Then run from the repo root:

```shell
# The bundled example: demo_imgs/query.jpg searched in demo_imgs/gallery-*.jpg; result images -> e_preds/
bash ./scripts/infer.sh 0 /path/to/GLCNet-Plus-PRW-epoch_12.pth
# Your own images. Arguments: GPU, checkpoint, query image, query box (x1,y1,x2,y2),
# gallery (a folder or a glob pattern), output folder
bash ./scripts/infer.sh 0 /path/to/GLCNet-Plus-PRW-epoch_12.pth my/query.jpg 10,20,120,400 my/gallery my/results
```

A checkpoint loads only into the configuration it was trained with: select its dataset with `task` in `configs/task.py` (`PRW` by default) and, for a non-default backbone size, its `bb` in `configs/model.py`; loading from Hugging Face needs neither. The checkpoint holds every weight, the DINOv3 backbone included, so the [DINOv3](https://github.com/facebookresearch/dinov3) weights file is not needed here: only training reads it (see [Paths and settings](#paths-and-settings)).

#### Inference notebook

[`tutorials/inference.ipynb`](tutorials/inference.ipynb) goes through a minimal search step by step, measures the time per frame and the peak GPU memory on your GPU, and can evaluate a checkpoint on a whole test set. Point it to a checkpoint with the environment variable `GLCNET_PLUS_CKPT`; it needs [`jupyter`](https://jupyter.org) on top of `requirements.txt`.

#### Online demo

Try it in the browser on the [Hugging Face Space](https://huggingface.co/spaces/ZhengPeng7/needle-in-the-crowd): upload or pick the query images, draw a box around each person to find, add the gallery images, and get the best matches of every query, ranked.


## Model Zoo

Every released model is listed below, with every place it can be downloaded from. **GitHub** is the checkpoint file attached to the [`weights` release](https://github.com/ZhengPeng7/GLCNet-Plus/releases/tag/weights) of this repo, which takes files up to 2 GiB; **Google Drive** is the folder of the checkpoint together with its evaluation records and training log, all of them in [one folder](https://drive.google.com/drive/folders/1Y5TggxpBJWUrmtcyw2pRNx5yp-Xu6jHp); **Hugging Face** is the model repo that loads with [`transformers`](https://github.com/huggingface/transformers), all of them in [this collection](https://huggingface.co/collections/ZhengPeng7/glcnet-plus-6b25c7f2af7c7852ad030c6a). Results are in %, without any test-time re-ranking (such as [CBGM](https://github.com/serend1p1ty/SeqNet)). The mAP / top-1 of a released model are those of its released weights; numbers taken from the paper are marked as such.

#### Standard and lite models

| | GLCNet+ | GLCNet+ lite |
| :-- | :-: | :-: |
| Backbone | [DINOv3-L](https://github.com/facebookresearch/dinov3) | [DINOv3-S+](https://github.com/facebookresearch/dinov3) |
| Parameters, frozen backbone included | 254M | **26M** |
| Inference time per [PRW](https://github.com/liangzheng06/PRW-baseline) frame | 36.9 ms | **12.6 ms** |
| [PRW](https://github.com/liangzheng06/PRW-baseline): mAP / top-1 | **76.1** / **94.7** | 67.6 / 93.8 |
| [CUHK-SYSU](https://github.com/ShuangLI59/person_search): mAP / top-1 | **98.6** / **98.8** | 97.2 / 97.7 |
| [MovieNet-PS](https://huggingface.co/datasets/ZhengPeng7/MovieNet-PS) (N = 10): mAP / top-1 | **61.3** / **92.8** | 54.6 / 90.6 |

Parameters and inference times are those of the paper, measured on an RTX 5090 with batch size 1 and bf16.

#### Models for general use in practical applications

*Not available yet.* The released models are each trained on the training split of one benchmark, which is what the paper compares; a model for general use would be trained on all of them together and on more data.

<!-- TODO(release): table of general-use weights with training sets, test sets, metrics and download links. -->

#### Models in the paper, for comparison on benchmarks

Each model is trained on the training split of one benchmark and tested on its test split.

| Benchmark | Backbone | Checkpoint | mAP&nbsp;/&nbsp;top&#8209;1 | Download |
| :--- | :---: | :--- | :---: | :---: |
| PRW | DINOv3-L | `GLCNet-Plus-PRW-epoch_12.pth` | 76.1&nbsp;/&nbsp;94.7 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-PRW-epoch_12.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/1f_EZQI6g3qk5Qo_6XS8B9vsI_NinhhIN)&nbsp;/ [Hugging&nbsp;Face](https://huggingface.co/ZhengPeng7/GLCNet-Plus-PRW) |
| CUHK-SYSU | DINOv3-L | `GLCNet-Plus-CUHK-SYSU-epoch_11.pth` | 98.6&nbsp;/&nbsp;98.8 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-CUHK-SYSU-epoch_11.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/11Nymw7lJp_83WeFb_i65ryOJBrNfBkHD)&nbsp;/ [Hugging&nbsp;Face](https://huggingface.co/ZhengPeng7/GLCNet-Plus-CUHK-SYSU) |
| MovieNet-PS, N&nbsp;=&nbsp;10 | DINOv3-L | `GLCNet-Plus-MovieNet-PS_N10-epoch_10.pth` | 61.3&nbsp;/&nbsp;92.8 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-MovieNet-PS_N10-epoch_10.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/159UJvY9LYS2UC9_rYsO00eMZcNejmTu-)&nbsp;/ [Hugging&nbsp;Face](https://huggingface.co/ZhengPeng7/GLCNet-Plus-MovieNet-PS_N10) |
| MovieNet-PS, N&nbsp;=&nbsp;30 | DINOv3-L | `GLCNet-Plus-MovieNet-PS_N30-epoch_9.pth` | 65.2&nbsp;/&nbsp;93.1 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-MovieNet-PS_N30-epoch_9.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/1PYymy11xn_TkKbrJiaDlpKAWU_zc0IxY)&nbsp;/ [Hugging&nbsp;Face](https://huggingface.co/ZhengPeng7/GLCNet-Plus-MovieNet-PS_N30) |
| MovieNet-PS, N&nbsp;=&nbsp;70 | DINOv3-L | `GLCNet-Plus-MovieNet-PS_N70-epoch_9.pth` | 67.0&nbsp;/&nbsp;93.5 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-MovieNet-PS_N70-epoch_9.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/1PpvKrosLg82oz-d6KaBfy1KMfvoXMIXt)&nbsp;/ [Hugging&nbsp;Face](https://huggingface.co/ZhengPeng7/GLCNet-Plus-MovieNet-PS_N70) |
| PRW | DINOv3-S+ (lite) | `GLCNet-Plus-PRW-bb_dino_v3_s_plus-epoch_10.pth` | 67.6&nbsp;/&nbsp;93.8 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-PRW-bb_dino_v3_s_plus-epoch_10.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/12ep2J5h7Ujn_5QlMbfWGtjuDzOLA_SIB)&nbsp;/ [Hugging&nbsp;Face](https://huggingface.co/ZhengPeng7/GLCNet-Plus_lite-PRW) |
| CUHK-SYSU | DINOv3-S+ (lite) | `GLCNet-Plus-CUHK-SYSU-bb_dino_v3_s_plus-epoch_12.pth` | 97.2&nbsp;/&nbsp;97.7 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-CUHK-SYSU-bb_dino_v3_s_plus-epoch_12.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/1ROga-w--SSCAbtUchcWOIrDUU__8OS9g)&nbsp;/ [Hugging&nbsp;Face](https://huggingface.co/ZhengPeng7/GLCNet-Plus_lite-CUHK-SYSU) |
| MovieNet-PS, N&nbsp;=&nbsp;10 | DINOv3-S+ (lite) | `GLCNet-Plus-MovieNet-PS_N10-bb_dino_v3_s_plus-epoch_10.pth` | 54.6&nbsp;/&nbsp;90.6 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-MovieNet-PS_N10-bb_dino_v3_s_plus-epoch_10.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/1G79b-t9Xz1Bc5a_c4lw2rblLNiiDUyVv)&nbsp;/ [Hugging&nbsp;Face](https://huggingface.co/ZhengPeng7/GLCNet-Plus_lite-MovieNet-PS_N10) |

+ CUHK-SYSU is tested with galleries of 100 images; with galleries of 500 images, the two CUHK-SYSU models reach 98.0 / 98.2 (DINOv3-L) and 96.1 / 96.8 (DINOv3-S+).
+ MovieNet-PS has several training splits, with at most N instances per identity; it is tested with galleries of 2,000 images.
+ The numbers are those of the released weights run by `scripts/eval.sh` in its default inference setting (bf16 weights). The evaluation records saved with the weights were written during training, with float32 weights under bf16 autocast, so they differ by up to 0.5; the record of the N = 30 model was also written with the test-time option `ctx_confirm_only_gating_test = True`, not the default of the code (`False`).
+ The models on Hugging Face hold the tensors of the checkpoints of this repo, unchanged; [Quick Start](#run-a-released-checkpoint-with-this-repo) shows how to write a checkpoint file from one. To load a checkpoint of a lite model with this repo, select its backbone in `configs/model.py`: `dino_v3_s_plus` (the index at the end of the `self.bb = [...]` list).

The ablation studies of the paper are run on GLCNet+ without [LoRA](https://github.com/microsoft/LoRA) on the backbone. Its results are the row *GLCNet+ without LoRA* of [Quantitative results on benchmarks](#quantitative-results-on-benchmarks), means over training runs; to load one of its checkpoints, switch the LoRA off with `trunk_lora_last_n_blocks` in `configs/model.py` (index 0 of its list).

| Benchmark | Backbone | Checkpoint | mAP&nbsp;/&nbsp;top&#8209;1 | Download |
| :--- | :---: | :--- | :---: | :---: |
| PRW | DINOv3-L | `GLCNet-Plus-PRW-without_trunk_lora-epoch_8.pth` | 73.6&nbsp;/&nbsp;94.5 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-PRW-without_trunk_lora-epoch_8.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/1QMW6aQNuPW-8VBRoznHT6oKilOXFzZRk) |
| CUHK-SYSU | DINOv3-L | `GLCNet-Plus-CUHK-SYSU-without_trunk_lora-epoch_12.pth` | 98.3&nbsp;/&nbsp;98.6 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-CUHK-SYSU-without_trunk_lora-epoch_12.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/1wRVnIebkQSc4_aIgNGL49r6G7imq5BwN) |
| MovieNet-PS, N&nbsp;=&nbsp;10 | DINOv3-L | `GLCNet-Plus-MovieNet-PS_N10-without_trunk_lora-epoch_10.pth` | 60.2&nbsp;/&nbsp;92.7 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-MovieNet-PS_N10-without_trunk_lora-epoch_10.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/1GwbgvBRSf-NUiU7WgcBjwE0dRBg8rRmB) |

The mAP / top-1 (%) are those of the released weights, evaluated as in the table above; with galleries of 500 images, the CUHK-SYSU model reaches 97.8 / 98.2.

#### Backbone scaling

The same model and training recipe with other DINOv3 sizes; in every size, [LoRA](https://github.com/microsoft/LoRA) is added to the later half of the frozen backbone blocks.

<details><summary>The sizes: parameters, inference time, mAP on the three benchmarks, and downloads</summary>

mAP (%) as in the paper: mean and standard deviation over training runs. Parameters count the whole model, frozen backbone included; the inference time is per PRW frame on an RTX 5090.

| DINOv3 | `bb` in `configs/model.py` | Params (M) | Inference (ms/frame) | [PRW](https://github.com/liangzheng06/PRW-baseline) | [CUHK-SYSU](https://github.com/ShuangLI59/person_search) | CUHK-SYSU, gallery of 500 | [MovieNet-PS](https://huggingface.co/datasets/ZhengPeng7/MovieNet-PS) (N = 10) |
| :---: | :-- | :---: | :---: | :---: | :---: | :---: | :---: |
| S | `dino_v3_s` | 20 | 11.7 | 65.62 ± 0.19 | 96.38 ± 0.27 | 94.95 ± 0.35 | 54.24 ± 0.26 |
| S+ (lite) | `dino_v3_s_plus` | 26 | 12.6 | 67.15 ± 0.49 | 97.16 ± 0.09 | 95.98 ± 0.22 | 54.55 ± 0.12 |
| B | `dino_v3_b` | 79 | 17.8 | 69.53 ± 0.36 | 97.34 ± 0.20 | 96.35 ± 0.17 | 57.01 ± 0.11 |
| **L (default)** | `dino_v3_l` | 254 | 36.9 | 75.90 ± 0.15 | 98.51 ± 0.08 | 98.04 ± 0.13 | 60.98 ± 0.53 |
| H+ | `dino_v3_h_plus` | 653 | 71.4 | 78.51 ± 0.17 | 98.62 ± 0.08 | 98.20 ± 0.03 | 63.81 ± 0.34 |

DINOv3-7B (`dino_v3_7b`), trained on PRW only, reaches 79.95 mAP there, with 5,225M parameters and 407.5 ms per frame.

The checkpoints of these sizes, one per benchmark; those of DINOv3-L are the GLCNet+ models above. The part after `bb_` in a file name is the backbone to select with `bb` in `configs/model.py` before loading the checkpoint. The mAP / top-1 (%) are those of the released weights, one training run each, evaluated as in the tables above; with galleries of 500 images, the CUHK-SYSU models reach 95.1 / 95.9 (S), 96.1 / 96.8 (S+), 96.3 / 96.8 (B) and 98.2 / 98.4 (H+).

| DINOv3 | Benchmark | Checkpoint | mAP&nbsp;/&nbsp;top&#8209;1 | Download |
| :---: | :--- | :--- | :---: | :---: |
| S | PRW | `GLCNet-Plus-PRW-bb_dino_v3_s-epoch_9.pth` | 66.2&nbsp;/&nbsp;93.1 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-PRW-bb_dino_v3_s-epoch_9.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/101VtBGRDPzK2U_FAI8g1up6ZQ2WB8InY) |
| S | CUHK-SYSU | `GLCNet-Plus-CUHK-SYSU-bb_dino_v3_s-epoch_12.pth` | 96.4&nbsp;/&nbsp;96.8 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-CUHK-SYSU-bb_dino_v3_s-epoch_12.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/1p73xPoJyeqd42Udnnyv4ie4WAw_uydj0) |
| S | MovieNet-PS, N&nbsp;=&nbsp;10 | `GLCNet-Plus-MovieNet-PS_N10-bb_dino_v3_s-epoch_10.pth` | 54.4&nbsp;/&nbsp;90.8 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-MovieNet-PS_N10-bb_dino_v3_s-epoch_10.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/1xHl6L_g9Q9ACJukbvFQj3k9aXLsr5wQw) |
| S+ (lite) | PRW | `GLCNet-Plus-PRW-bb_dino_v3_s_plus-epoch_10.pth` | 67.6&nbsp;/&nbsp;93.8 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-PRW-bb_dino_v3_s_plus-epoch_10.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/12ep2J5h7Ujn_5QlMbfWGtjuDzOLA_SIB)&nbsp;/ [Hugging&nbsp;Face](https://huggingface.co/ZhengPeng7/GLCNet-Plus_lite-PRW) |
| S+ (lite) | CUHK-SYSU | `GLCNet-Plus-CUHK-SYSU-bb_dino_v3_s_plus-epoch_12.pth` | 97.2&nbsp;/&nbsp;97.7 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-CUHK-SYSU-bb_dino_v3_s_plus-epoch_12.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/1ROga-w--SSCAbtUchcWOIrDUU__8OS9g)&nbsp;/ [Hugging&nbsp;Face](https://huggingface.co/ZhengPeng7/GLCNet-Plus_lite-CUHK-SYSU) |
| S+ (lite) | MovieNet-PS, N&nbsp;=&nbsp;10 | `GLCNet-Plus-MovieNet-PS_N10-bb_dino_v3_s_plus-epoch_10.pth` | 54.6&nbsp;/&nbsp;90.6 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-MovieNet-PS_N10-bb_dino_v3_s_plus-epoch_10.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/1G79b-t9Xz1Bc5a_c4lw2rblLNiiDUyVv)&nbsp;/ [Hugging&nbsp;Face](https://huggingface.co/ZhengPeng7/GLCNet-Plus_lite-MovieNet-PS_N10) |
| B | PRW | `GLCNet-Plus-PRW-bb_dino_v3_b-epoch_11.pth` | 70.0&nbsp;/&nbsp;93.7 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-PRW-bb_dino_v3_b-epoch_11.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/1f6s8njrkXDbLt7fuO410Mi5a2qU07ZV6) |
| B | CUHK-SYSU | `GLCNet-Plus-CUHK-SYSU-bb_dino_v3_b-epoch_12.pth` | 97.5&nbsp;/&nbsp;97.9 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-CUHK-SYSU-bb_dino_v3_b-epoch_12.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/17WziK9KM7qVrIsrE-6eSwUXAYYY7lNLx) |
| B | MovieNet-PS, N&nbsp;=&nbsp;10 | `GLCNet-Plus-MovieNet-PS_N10-bb_dino_v3_b-epoch_10.pth` | 57.1&nbsp;/&nbsp;91.7 | [GitHub](https://github.com/ZhengPeng7/GLCNet-Plus/releases/download/weights/GLCNet-Plus-MovieNet-PS_N10-bb_dino_v3_b-epoch_10.pth)&nbsp;/ [Google&nbsp;Drive](https://drive.google.com/drive/folders/1opuOkRc2cfnuo65fNVv6R7bP3b2-HWsy) |
| H+ | PRW | `GLCNet-Plus-PRW-bb_dino_v3_h_plus-epoch_10.pth` | 78.9&nbsp;/&nbsp;95.1 | [Google&nbsp;Drive](https://drive.google.com/drive/folders/1_3SXwHlh_Qq0Ei8ZiaXqYvllQxPqm70G) (2.4 GiB, over the file size limit of GitHub Releases) |
| H+ | CUHK-SYSU | `GLCNet-Plus-CUHK-SYSU-bb_dino_v3_h_plus-epoch_11.pth` | 98.7&nbsp;/&nbsp;98.9 | [Google&nbsp;Drive](https://drive.google.com/drive/folders/1Rlyg9-McHOg_QK0EskNJima2jJgLq8Xy) (2.4 GiB, over the file size limit of GitHub Releases) |
| H+ | MovieNet-PS, N&nbsp;=&nbsp;10 | `GLCNet-Plus-MovieNet-PS_N10-bb_dino_v3_h_plus-epoch_9.pth` | 64.5&nbsp;/&nbsp;93.4 | [Google&nbsp;Drive](https://drive.google.com/drive/folders/1S8RkSkvkJnNmscVojNvdS_czNHyhAImN) (2.4 GiB, over the file size limit of GitHub Releases) |
| 7B | PRW | `GLCNet-Plus-PRW-bb_dino_v3_7b-epoch_9.pth` | 80.1&nbsp;/&nbsp;96.0 | [Google&nbsp;Drive](https://drive.google.com/drive/folders/1MShuN7arhGVzaAETXRKziygQETq6iz1O) (19.5 GiB, over the file size limit of GitHub Releases) |

</details>


## Results

#### Results in practical applications

*Coming with the models for general use.*

<!-- TODO(release): results of the general-use weights on their test sets, with visual examples. -->

#### Quantitative results on benchmarks

mAP / top-1 (%), without test-time re-ranking unless marked. [MovieNet-PS](https://huggingface.co/datasets/ZhengPeng7/MovieNet-PS): training split N = 10, galleries of 2,000 images.

| Method | Backbone | [CUHK-SYSU](https://github.com/ShuangLI59/person_search) | [PRW](https://github.com/liangzheng06/PRW-baseline) | [MovieNet-PS](https://huggingface.co/datasets/ZhengPeng7/MovieNet-PS) |
| :--- | :---: | :---: | :---: | :---: |
| [GLCNet](https://github.com/ZhengPeng7/GLCNet) (ICASSP 2023) | ResNet-50 | 95.6 / 96.1 | 47.0 / 85.5 | 45.9 / 85.6 |
| [SeqNeXt+GFN](https://github.com/LukeJaffe/GFN) ‡ (WACV 2023) | ConvNeXt-B | 96.4 / 97.0 | 58.3 / 92.4 | 43.6 / 87.3 |
| [SEAS](https://github.com/whbdmu/SEAS) (IJCAI 2024) | ConvNeXt-B | 97.1 / 97.8 | 60.5 / 89.5 | 47.3 / 84.7 |
| [DiffPS](https://github.com/PerceptualAI-Lab/DiffPS) (ICCV 2025) | SD-2.1 UNet | 97.8 / 98.4 | 62.0 / 91.0 | 43.5 / 87.5 |
| GLCNet+ without [LoRA](https://github.com/microsoft/LoRA) | [DINOv3-L](https://github.com/facebookresearch/dinov3) | 98.3 / 98.6 | 73.3 / **94.7** | 59.9 / 92.6 |
| **GLCNet+** | [DINOv3-L](https://github.com/facebookresearch/dinov3) | **98.5** / **98.8** | **75.9** / 94.6 | **61.0** / **93.0** |

‡ with added test-time re-scoring. The three other methods are those with the best mAP or top-1 on a benchmark among the previous methods of the paper's comparison; their MovieNet-PS results are from our retraining with their released code. The rows of GLCNet+ are means over training runs, so they differ by a few tenths from the single released checkpoints of the [Model Zoo](#model-zoo).

<p align="center"><img src="https://drive.google.com/thumbnail?id=1iMTZyBLjL7lSEX03IX2yw3Pj8tOyNNBq&sz=h600" alt="PRW mAP against inference time per frame for GLCNet+ on six DINOv3 sizes and for previous methods: GLCNet+ lies above all of them at every size" height="300" /></p>

PRW mAP against the inference time per frame (from the paper; times measured by us in each method's precision; † with [CBGM](https://github.com/serend1p1ty/SeqNet), ‡ with added test-time re-scoring).

<details><summary>All compared methods on the three benchmarks</summary>

The comparison table of the paper, with its caption; numbers in brackets are reference indices in the paper.

<p align="center"><picture><source media="(min-width: 769px) and (min-resolution: 1.5dppx), (min-width: 769px) and (-webkit-min-device-pixel-ratio: 1.5)" srcset="https://drive.google.com/thumbnail?id=1ubC0maWLcW6sLBSgKbVETUUlOdabdDuN&sz=w2000" /><img src="https://drive.google.com/thumbnail?id=1ubC0maWLcW6sLBSgKbVETUUlOdabdDuN&sz=w1000" alt="The comparison table of the paper: GLCNet+ and the previous two-step and one-step person search methods on CUHK-SYSU, PRW and MovieNet-PS, mAP and top-1" width="100%" /></picture></p>

</details>

#### Qualitative results

<details><summary>Hard queries on PRW: fully visible, truncated by the frame border, mostly occluded</summary>

Three [PRW](https://github.com/liangzheng06/PRW-baseline) queries with the top-3 gallery detections ranked by GLCNet and by GLCNet+ without and with group context (from the paper).

<p align="center"><picture><source media="(min-width: 769px) and (min-resolution: 1.5dppx), (min-width: 769px) and (-webkit-min-device-pixel-ratio: 1.5)" srcset="https://drive.google.com/thumbnail?id=1zHE9OAEMlptRrG1t6Wp5OfGiCiCNqIqX&sz=w2000" /><img src="https://drive.google.com/thumbnail?id=1zHE9OAEMlptRrG1t6Wp5OfGiCiCNqIqX&sz=w1000" alt="Three PRW queries, one fully visible, one truncated by the frame border and one mostly occluded by a companion, each with the top-3 gallery detections of GLCNet and of GLCNet+ without and with group context, and the rank-1 detection of GLCNet+ in its gallery frame" width="100%" /></picture></p>

</details>

<details><summary>Comparison with other methods on PRW</summary>

The rank-1 gallery detection of each method in its full frame, and the rank of its first true match (from the paper).

<p align="center"><picture><source media="(min-width: 769px) and (min-resolution: 1.5dppx), (min-width: 769px) and (-webkit-min-device-pixel-ratio: 1.5)" srcset="https://drive.google.com/thumbnail?id=1hhnqsKn7SmUZ0lipLss0se7oFYhbl9J1&sz=w2000" /><img src="https://drive.google.com/thumbnail?id=1hhnqsKn7SmUZ0lipLss0se7oFYhbl9J1&sz=w1000" alt="Two PRW queries with the rank-1 gallery detection of GLCNet+, SEAS, PSTR and ROI-AlignPS, each in its full frame, and the rank of the first true match of each method" width="100%" /></picture></p>

</details>

#### Efficiency

Costs measured by us on a single RTX 5090, one frame at a time, in each method's own precision. Parameters include frozen backbones; MACs are counted at an input of about `843x1500`.

| Method | Params (M) | MACs (G) | Inference (ms/frame) ↓ | Peak memory (GB) ↓ | [CUHK-SYSU](https://github.com/ShuangLI59/person_search) mAP ↑ | [PRW](https://github.com/liangzheng06/PRW-baseline) mAP ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [NAE](https://github.com/dichen-cd/NAE4PS) | 33.4 | 376.1 | 22.0 | 1.01 | 91.5 | 43.3 |
| [AlignPS](https://github.com/daodaofr/AlignPS) | 42.2 | 281.8 | 16.1 | 0.99 | 93.1 | 45.9 |
| [SeqNet](https://github.com/serend1p1ty/SeqNet) | 48.4 | 379.2 | 23.2 | 1.06 | 93.8 | 46.7 |
| [COAT](https://github.com/Kitware/COAT) | 37.0 | 302.1 | 31.2 | 2.17 | 94.2 | 53.3 |
| [GLCNet](https://github.com/ZhengPeng7/GLCNet) | 54.0 | 406.1 | 24.1 | 1.08 | 95.6 | 47.0 |
| **GLCNet+** | 254.0 | 2,333.9 | 36.9 | 1.14 | **98.5** | **75.9** |

About 215M of the parameters of GLCNet+ belong to the frozen DINOv3-L; the four modules account for 13.7M parameters and about 1% of the MACs. For tighter budgets, see the smaller backbones in [Backbone scaling](#backbone-scaling). [`tutorials/inference.ipynb`](tutorials/inference.ipynb) measures the time per frame and the peak memory on your own GPU.


## Usage

#### Environment setup

```shell
git clone https://github.com/ZhengPeng7/GLCNet-Plus.git && cd GLCNet-Plus
conda create -n glcnet-plus python=3.12 pip -y && conda activate glcnet-plus
pip install -r requirements.txt
```

We develop with Python 3.12 and [PyTorch](https://pytorch.org) 2.14, and ran the commands of this README in a fresh environment installed as above (PyTorch 2.16).

#### Dataset preparation

Download the datasets from their official pages and put them under one folder, `data_root_dir`:

```
${data_root_dir}/
├── cuhk_sysu/      # CUHK-SYSU:   Image/SSM/, annotation/ (Images.mat, pool.mat, test/train_test/)
├── prw/            # PRW:         frames/, annotations/, frame_train.mat, frame_test.mat, query_info.txt
└── MovieNet-PS/    # MovieNet-PS: Image/, annotation/ (Images.mat, pool_<N>.mat, test/train_test/)
```

<details><summary>Each dataset: official page, number of images, paper and data license</summary>

| Dataset | Official page | Role (images) | Paper | License of the data |
| :-- | :-- | :-- | :-- | :-- |
| [CUHK-SYSU](https://github.com/ShuangLI59/person_search) | GitHub | training (11,206), test (6,978; 2,900 queries, each with its own gallery) | [CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Xiao_Joint_Detection_and_CVPR_2017_paper.html) | [Non-commercial research or education, no redistribution (terms in the README.txt of the dataset)](https://github.com/ShuangLI59/person_search) |
| [PRW](https://github.com/liangzheng06/PRW-baseline) | GitHub | training (5,704), test (6,112; 2,057 queries, each searched in all the other test frames) | [CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Zheng_Person_Re-Identification_in_CVPR_2017_paper.html) | [Not stated](https://github.com/liangzheng06/PRW-baseline) |
| [MovieNet-PS](https://huggingface.co/datasets/ZhengPeng7/MovieNet-PS) | Hugging Face | training (18,714 / 48,974 / 92,043 for N = 10 / 30 / 70), test (44,520 for galleries of 2,000 images; 1,000 queries) | [ICASSP 2023](https://ieeexplore.ieee.org/document/10096010) | [CC BY-NC-SA 4.0, non-commercial research or education](https://huggingface.co/datasets/ZhengPeng7/MovieNet-PS) |

`License of the data` is what the authors of a dataset state for its data, with a link to their statement, or to the official page where the statement is not online or they state none.

</details>

#### Paths and settings

All settings are plain Python, in `configs/`; there is no yaml file.

<details><summary>The settings you need first: data and weights folders, dataset, backbone, input size, batch size</summary>

| What | Where | Default |
| :-- | :-- | :-- |
| Root of data and backbone weights | `sys_home_dir` in `configs/config.py` | `/workspace`: set it to your own root |
| Data | `data_root_dir` in `configs/config.py` | `${sys_home_dir}/datasets/ps` |
| Backbone weights (training only) | `weights_root_dir` in `configs/model.py` | `${sys_home_dir}/weights/cv` |
| Dataset | `task` in `configs/task.py` | `PRW` (others: `CUHK-SYSU`, `MVN` = MovieNet-PS) |
| Training split of MovieNet-PS | `mvn_train_appN` in `configs/task.py` | `10` |
| Gallery sizes of the evaluation | `gallery_sizes` in the entry of the dataset in `dataset_settings`, `configs/task.py` | CUHK-SYSU: 100 and 500; MovieNet-PS: 2,000 (one size per run; others: 4,000, 10,000); PRW has no gallery size: a query is searched in all the other test frames |
| Backbone | `bb` in `configs/model.py` | `dino_v3_l` |
| [LoRA](https://github.com/microsoft/LoRA) on the backbone | `trunk_lora_last_n_blocks` in `configs/model.py` | the later half of the frozen blocks (index 0 of its list turns it off) |
| Input size, epochs, batch size per GPU | the entry of the dataset in `dataset_settings`, `configs/task.py` | shorter side 900, longer side at most 1500, 12 epochs, 3 frames (MovieNet-PS: 480, 1280, 10 epochs, 5 frames) |
| Number of GPUs for training | `train_num_processes` in `configs/train.py` | `1` |
| Loss terms and their weights | `loss_weights` in `configs/loss.py` | - |
| Precision of inference on a GPU | `inference_with_bf16_weights_without_autocast` in `configs/misc.py` | `True`: bf16 weights, without autocast. `False`: float32 weights under bf16 autocast, as in training |

</details>

<details><summary>DINOv3 backbone weights (for training only): where the code looks for them and how to download them</summary>

Only training needs the [DINOv3](https://github.com/facebookresearch/dinov3) weights file: it initializes the frozen backbone and the heads that continue it. Evaluation and inference with a checkpoint do not read it (the checkpoint holds every weight, the backbone included), and neither do the models on [Hugging Face](#load-glcnet-from-hugging-face). In the code, `GLCNet()` does not read it by default and `train.py` builds `GLCNet(pretrained=True)`; do the same when you train from scratch in your own code. Training looks for the file at `${weights_root_dir}/DINOv3-timm/<name>.pth`, by default `vit_large_patch16_dinov3.lvd1689m.pth`.

The code builds DINOv3 with [timm](https://github.com/huggingface/pytorch-image-models), so take the weights from timm's copies on Hugging Face (table below). They are released under the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license), and using them means accepting its terms. In the environment set up above, run:

```python
import timm, torch

name = 'vit_large_patch16_dinov3.lvd1689m'   # pick the size from the table below
model = timm.create_model(name, pretrained=True, features_only=True)
torch.save(model.state_dict(), f'{name}.pth')
```

Then move the `.pth` file it writes into `${weights_root_dir}/DINOv3-timm/` (create the folder if needed). Keep `features_only=True`: the code builds the backbone as a timm feature extractor.

| DINOv3 | `bb` in `configs/model.py` | `name` (the file name without `.pth`) |
| :---: | :-- | :-- |
| S | `dino_v3_s` | [`vit_small_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) |
| S+ | `dino_v3_s_plus` | [`vit_small_plus_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_small_plus_patch16_dinov3.lvd1689m) |
| B | `dino_v3_b` | [`vit_base_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m) |
| L (default) | `dino_v3_l` | [`vit_large_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m) |
| H+ | `dino_v3_h_plus` | [`vit_huge_plus_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_huge_plus_patch16_dinov3.lvd1689m) |
| 7B | `dino_v3_7b` | [`vit_7b_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_7b_patch16_dinov3.lvd1689m) |

</details>

#### Run

```shell
# Train on the dataset selected in configs/task.py; the run goes to ckpts/RUN_NAME_DATASET/.
bash ./scripts/train.sh GPU_IDS RUN_NAME
# Example: bash ./scripts/train.sh 0 my_run        (on PRW, the run folder is ckpts/my_run_prw/)

# Evaluate the weights of a run, or any checkpoint file.
bash ./scripts/eval.sh GPU_IDS RUN_NAME
bash ./scripts/eval.sh GPU_IDS RUN_NAME /path/to/checkpoint.pth

# Search your own images with a run or a checkpoint file (see Quick Start).
bash ./scripts/infer.sh GPU_ID RUN_NAME|CKPT_PATH [QUERY_IMG] [QUERY_BOX] [GALLERY] [OUT_DIR]

# Collect the results of any number of runs into one table;
# add --bf16-inference for the results written by eval.sh.
python tools/collect_results.py ckpts/
```

<details><summary>Training: what a run writes, several GPUs, which epoch is the result</summary>

- A run writes its log (`training.log`), its weights and its result row (`eval_results.jsonl`: one JSON record, the result of the run; `epochs_eval.jsonl` records every evaluation made during training) to `ckpts/RUN_NAME_DATASET/`, where `DATASET` is the folder name of the dataset: `prw`, `cuhk_sysu` or `MovieNet-PS`. The launcher refuses to start when that folder already exists: pick a new `RUN_NAME` or move the old folder away first.
- By default (`eval_only_last_ckpt = True` in `configs/misc.py`), only the last epoch is evaluated: its weights are saved as `epoch_last.pth` just before, and that evaluation is the result of the run. With `False`, the evaluation runs from the dataset's `eval_start_epoch` (`configs/task.py`) on, the best epoch (by mAP + 0.5 x top-1) is the result of the run, and its weights are saved as `epoch_best.pth`.
- Several GPUs: set `train_num_processes` in `configs/train.py` to the number of GPUs (one process per GPU), then list them, e.g. `bash ./scripts/train.sh 0,1,2,3 my_run`; the run stops at once when the two numbers differ. The learning rate does not change with the number of GPUs.
- `bash ./scripts/train_test.sh GPU_IDS N_RUNS RUN_NAME` trains `N_RUNS` runs one after another.

</details>

<details><summary>Evaluation: which weights, CBGM, several GPUs, direct calls</summary>

- `bash ./scripts/eval.sh GPU_IDS RUN_NAME [best|last|latest|CKPT_PATH] [--cbgm] [--use_cache] [--save_cache]`. Without a third argument it evaluates the weights that training reports: `epoch_last.pth` with `eval_only_last_ckpt = True` (the default), `epoch_best.pth` otherwise.
- Results are without CBGM, the test-time re-ranking of [SeqNet](https://github.com/serend1p1ty/SeqNet); `--cbgm` turns it on. Flags are read from the fourth argument on, so name the weights first, e.g. `bash ./scripts/eval.sh 0 my_run last --cbgm`.
- With several GPUs (e.g. `bash ./scripts/eval.sh 0,1 my_run`), the processes share the images and give the results of one GPU.
- The console log and the result row (`eval_results.jsonl`) are written next to the evaluated checkpoint. A checkpoint can also be evaluated directly: `python eval.py --ckpt /path/to/checkpoint.pth`.
- `eval.py` and `demo.py` run with bf16 weights and without autocast on a GPU. Training-time evaluations use float32 weights under bf16 autocast, which is how the released results were recorded; set `inference_with_bf16_weights_without_autocast = False` in `configs/misc.py` to evaluate that way.
- `python tools/collect_results.py ckpts/` prints one row per run and, above it, the mean ± std over the runs it found. All the runs of this clone form one group by default: pass only the runs that repeat one setting, or see `--group-by`. It takes the results of one of the two inference settings above at a time: those written by training by default, those written by `eval.sh` with `--bf16-inference`.

</details>


## MovieNet-PS

To take person search to a more challenging setting, movies, we built MovieNet-PS from the character boxes and identities of [MovieNet](https://movienet.github.io/): about 160K frames and 3K identities, with training splits of several sizes (at most N instances per identity) and test galleries of several sizes, in the format and structure of [CUHK-SYSU](https://github.com/ShuangLI59/person_search). It was introduced with [GLCNet](https://github.com/ZhengPeng7/GLCNet) (ICASSP 2023).

Download it from [its Hugging Face dataset page](https://huggingface.co/datasets/ZhengPeng7/MovieNet-PS) or from [BaiduDisk](https://pan.baidu.com/s/1MXxbuEQ9F5Y220t-Kw6cJg?pwd=PSWD) (about 25 GB, frames and annotations).


## Repository Structure

<details><summary>Folder tree, with what each folder holds</summary>

```
GLCNet-Plus/
├── configs/        # all settings: task (dataset), data, model, training, loss, misc
├── models/         # model (glcnet/), DINOv3 backbone and heads (backbones/), part and scene modules (modules/)
├── losses/         # detection losses, OIM, cross-batch memory, the loss dashboard
├── datasets/       # CUHK-SYSU, PRW, MovieNet-PS
├── utils/          # transforms, helpers, bipartite matching for CBGM
├── scripts/        # train / eval / infer shell entries; rm_cache.sh deletes caches and all run outputs
├── tools/          # collect the results of several runs into one table
├── tutorials/      # inference notebook
├── demo_imgs/      # one query and five gallery images for the bundled example
├── train.py  eval.py  eval_func.py  demo.py
├── requirements.txt
└── LICENSE
```

</details>


## Third-Party Creations

If you build something with GLCNet+, open an issue or a PR and we will be glad to list it here.


## Acknowledgement

This work builds on [SeqNet](https://github.com/serend1p1ty/SeqNet), the codebase GLCNet started from, and we sincerely thank its authors.


## License

Everything we release for GLCNet+ -- the code, the models and the weights -- is under the [MIT License](LICENSE).

Since GLCNet+ uses the DINOv3 weights for its backbone, the use of the released weights must also follow the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md); a copy of that license accompanies the weights. The datasets keep the terms of their own authors (see [Dataset preparation](#dataset-preparation)).


## Citation

<!-- TODO(release): add the BibTeX of GLCNet+ as the first entry once the paper is public (entries newest first). -->
```bibtex
@inproceedings{qin2023movienet,
  title={MovieNet-PS: a large-scale person search dataset in the wild},
  author={Qin, Jie and Zheng, Peng and Yan, Yichao and Quan, Rong and Cheng, Xiaogang and Ni, Bingbing},
  booktitle={IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={1--5},
  year={2023},
  organization={IEEE}
}

@article{zheng2021glcnet,
  title={Global-local context network for person search},
  author={Zheng, Peng and Qin, Jie and Yan, Yichao and Liao, Shengcai and Ni, Bingbing and Cheng, Xiaogang and Shao, Ling},
  journal={arXiv preprint arXiv:2112.02500},
  volume={8},
  year={2021}
}
```


## Contact

Any questions, discussions, or even complaints: feel free to open an issue here (recommended) or send an e-mail to zhengpeng0108@gmail.com.
