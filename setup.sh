#!/usr/bin/env bash
set -euo pipefail

log() {
  echo
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

run() {
  log "Running: $*"
  "$@"
}

log "Starting environment setup"

log "Initializing git submodules"
git submodule update --init --recursive

log "Creating conda environment from environments/default.yml"
conda env create -f environment.yml || log "Conda env may already exist; continuing"

log "Activating conda environment: VF-FruitRecon"
set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate VF-FruitRecon
set -u

log "Python path: $(which python)"
log "Python version: $(python --version)"

# -------------------------
# Module 1
# -------------------------
log "Setting up sam-3d-objects"
cd sam-3d-objects

export PIP_EXTRA_INDEX_URL="https://pypi.ngc.nvidia.com https://download.pytorch.org/whl/cu121"

log "Installing sam3d-objects core dependencies"
pip install -e '.[dev]'

log "Installing PyTorch3D dependencies"
pip install -e '.[p3d]'

export PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html"

log "Installing inference dependencies"
pip install -e '.[inference]'

log "Patching Hydra"
dos2unix ./patching/hydra
./patching/hydra

cd ..

# -------------------------
# Module 2
# -------------------------
log "Setting up Grounded-Segment-Anything"
cd Grounded-Segment-Anything

export AM_I_DOCKER=False
export BUILD_WITH_CUDA=True
if command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(which nvcc)")")")"
fi

log "Installing segment_anything"
python -m pip install -e segment_anything

log "Installing GroundingDINO"
pip install --no-build-isolation -e GroundingDINO

log "Installing diffusers[torch]"
pip install --upgrade 'diffusers[torch]'

log "Updating nested submodules"
git submodule update --init --recursive

log "Installing grounded-sam-osx"
cd grounded-sam-osx
bash install.sh
cd ..

if [ ! -d "recognize-anything" ]; then
  log "Cloning recognize-anything"
  git clone https://github.com/xinyu1205/recognize-anything.git
else
  log "recognize-anything already exists; skipping clone"
fi

log "Installing recognize-anything requirements"
pip install -r ./recognize-anything/requirements.txt

log "Installing recognize-anything editable"
pip install -e ./recognize-anything/

cd ..

# -------------------------
# Module 3
# -------------------------
log "Setting up FoundationStereo"
cd FoundationStereo

log "Installing flash-attn"
pip install flash-attn --no-build-isolation

cd ..

# -------------------------
pip install fast-simplification
log "Setup completed successfully"