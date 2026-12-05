# Source this before working: `source env.sh`. Keeps every install/cache inside the repo.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
source "$REPO/.venv/bin/activate"
export PIP_CACHE_DIR="$REPO/.cache/pip"
export TORCH_HOME="$REPO/.cache/torch"
export HF_HOME="$REPO/.cache/huggingface"
export XDG_CACHE_HOME="$REPO/.cache"
export MPLCONFIGDIR="$REPO/.cache/matplotlib"
export PYTHONPATH="$REPO/third_party/auto_avsr:$REPO/src:$PYTHONPATH"
