#!/usr/bin/env bash
# setup_post.sh
# =============
# Run this AFTER `conda env create -f environment.yml && conda activate cogact`.
#
# Why a separate script?
# ----------------------
# A few things cannot live in environment.yml:
#   1. `prismatic` is a local module shipped as `prismatic_new/` in this repo,
#      but every import says `from prismatic. ...` -- we need a symlink.
#   2. `cogact` (the local package) and `dlimp` (GitHub-only) cannot be
#      `conda env create`-installed because the former is local and the
#      latter has no PyPI release.
#   3. `flash-attn` requires torch to already be importable when its
#      setup.py runs, so it must be installed AFTER torch -- which only
#      happens after the conda env exists.
#
# Usage
# -----
#     conda activate cogact
#     bash setup_post.sh                 # core only
#     INSTALL_FLASH_ATTN=1 bash setup_post.sh  # also build flash-attn

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

# ---------- sanity checks -------------------------------------------------
if [ -z "${CONDA_PREFIX:-}" ]; then
    echo "[setup_post] ERROR: no conda env active. Run 'conda activate cogact' first." >&2
    exit 1
fi
if [ "${CONDA_DEFAULT_ENV:-}" != "cogact" ]; then
    echo "[setup_post] WARNING: active env is '$CONDA_DEFAULT_ENV', not 'cogact'."
fi

echo "[setup_post] Repo dir: $REPO_DIR"
echo "[setup_post] Python:   $(which python)"
echo "[setup_post] Torch:    $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo MISSING)"

# ---------- 1. symlink prismatic_new -> prismatic ------------------------
echo ""
echo ">>> [1/4] Symlink prismatic_new -> prismatic"
if [ -L "prismatic" ] || [ -d "prismatic" ]; then
    echo "    already exists, skipping"
elif [ -d "prismatic_new" ]; then
    ln -s prismatic_new prismatic
    echo "    created: prismatic -> prismatic_new"
else
    echo "    ERROR: neither 'prismatic' nor 'prismatic_new' folder found" >&2
    exit 1
fi

# ---------- 2. patch the action_model hardcoded import -------------------
echo ""
echo ">>> [2/4] Patch action_model/action_model.py (broken absolute import)"
if grep -q "from CogACT\.action_model" action_model/action_model.py 2>/dev/null; then
    python - <<'PY'
import pathlib, re
p = pathlib.Path("action_model/action_model.py")
src = p.read_text()
patched = (src
    .replace("import sys\n", "")
    .replace("sys.path.append('/home/cx/4dvla_cx/4D_VLA')\n", "")
    .replace("from CogACT.action_model.", "from .")
)
p.write_text(patched)
print("    patched")
PY
else
    echo "    already patched, skipping"
fi

# ---------- 3. install local 'cogact' + GitHub-only 'dlimp' --------------
echo ""
echo ">>> [3/4] Install local 'cogact' package"
pip install --no-cache-dir -e . --no-deps

echo ""
echo ">>> [3.5/4] Install dlimp from GitHub"
pip install --no-cache-dir "git+https://github.com/kvablack/dlimp.git" --no-deps

# ---------- 4. (optional) flash-attn -------------------------------------
echo ""
if [ "${INSTALL_FLASH_ATTN:-0}" = "1" ]; then
    echo ">>> [4/4] Install flash-attn (skipped by default; set INSTALL_FLASH_ATTN=1)"
    echo "          Note: inference (predict_action) does NOT require flash-attn."
    pip install --no-cache-dir "flash-attn==2.7.2.post1" --no-build-isolation
else
    echo ">>> [4/4] Skipping flash-attn (not required for inference / visualisation)"
    echo "          To install: INSTALL_FLASH_ATTN=1 bash setup_post.sh"
fi

# ---------- final sanity check -------------------------------------------
echo ""
echo ">>> [verify] Importing core modules"
python - <<'PY'
import importlib, sys
mods = [
    ("numpy",                   None),
    ("tensorflow",              None),
    ("torch",                   None),
    ("transformers",            None),
    ("dlimp",                   None),
    ("prismatic.models.vlms.prismatic", "PrismaticVLM"),
    ("vla",                     "load_vla"),
    ("action_model.action_model", "ActionModel"),
]
ok = True
for mod, attr in mods:
    try:
        m = importlib.import_module(mod)
        if attr and not hasattr(m, attr):
            raise AttributeError(f"{mod}.{attr} missing")
        ver = getattr(m, "__version__", "?")
        print(f"    {mod:<40s} OK ({ver})")
    except Exception as e:
        print(f"    {mod:<40s} FAIL: {e}", file=sys.stderr)
        ok = False
sys.exit(0 if ok else 1)
PY

echo ""
echo "================================================================="
echo "Setup complete. Next steps:"
echo "  export MSE=0.5 BALANCE=0.1 KD=0.5 TRAIN_ROUTE=FALSE"
echo "  python tam/load_rlbench_frame.py --list 5"
echo "  python tam/demo_mole_vla.py --help"
echo "================================================================="
