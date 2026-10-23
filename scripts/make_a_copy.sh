#!/bin/bash
repo=$1
[ -n "${repo}" ] || { echo "Usage: $0 <dst_repo_name>" >&2; exit 1; }
mkdir ../${repo}
cp ./*.py ../${repo}

echo "$(pwd) -> ../${repo}"

mkdir ../${repo}/scripts
cp ./scripts/*.sh ../${repo}/scripts

mkdir ../${repo}/configs
cp ./configs/*.py ../${repo}/configs

mkdir ../${repo}/utils
cp ./utils/*.py ../${repo}/utils

mkdir ../${repo}/losses
cp ./losses/*.py ../${repo}/losses

mkdir ../${repo}/models
mkdir ../${repo}/models/backbones
mkdir ../${repo}/models/glcnet
mkdir ../${repo}/models/modules
cp ./models/*.py ../${repo}/models
cp ./models/backbones/*.py ../${repo}/models/backbones
cp ./models/glcnet/*.py ../${repo}/models/glcnet
cp ./models/modules/*.py ../${repo}/models/modules

mkdir ../${repo}/datasets
cp ./datasets/*.py ../${repo}/datasets

mkdir ../${repo}/tools
cp ./tools/*.py ../${repo}/tools

# Top-level files and asset dirs (README, LICENSE, requirements, demo images).
cp ./*.md ./*.txt ./LICENSE ../${repo}
cp -r ./demo_imgs ./README.assets ../${repo}

cp -r ./.git* ../${repo}
