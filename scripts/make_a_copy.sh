#!/bin/bash
# Any failed cp aborts with its exit code, so a half-made copy never gets a source_commit.txt stamp.
set -e
repo=$1
[ -n "${repo}" ] || { echo "Usage: $0 <dst_repo_name>" >&2; exit 1; }
# The copy carries no .git: its source commit goes to source_commit.txt (utils.git_short_sha), taken before anything is
# created; dirty = git status --porcelain non-empty (untracked files count, they are copied too).
[ "$(git rev-parse --show-toplevel 2>/dev/null)" = "$(pwd -P)" ] || { echo "$0 must run from the git top-level ($(pwd -P) is not one)" >&2; exit 1; }
sha=$(git rev-parse HEAD) || exit 1
porcelain=$(git --no-optional-locks status --porcelain) || exit 1
mkdir ../${repo} || exit 1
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
cp -r ./demo_imgs ../${repo}

echo "${sha} dirty=$([ -z "${porcelain}" ] && echo 0 || echo 1)" > ../${repo}/source_commit.txt
