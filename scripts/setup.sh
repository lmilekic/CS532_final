#!/usr/bin/env bash
# One-time setup: create .venv with Python 3.11+ and install requirements.txt.
# Uses uv if it's installed (and downloads Python 3.11 if needed); otherwise
# falls back to python3.11+ found on PATH with the standard venv module.
#
# Usage: scripts/setup.sh
#        PYTHON=/path/to/python3.12 scripts/setup.sh   # pick an interpreter explicitly
set -euo pipefail

cd "$(dirname "$0")/.."

# Don't let an already-activated venv from another project capture the install.
unset VIRTUAL_ENV

venv_python() {
    if [[ -x .venv/Scripts/python.exe ]]; then
        printf '%s\n' .venv/Scripts/python.exe
    elif [[ -x .venv/bin/python ]]; then
        printf '%s\n' .venv/bin/python
    else
        return 1
    fi
}

if [[ -z "${PYTHON:-}" ]] && command -v uv >/dev/null 2>&1; then
    echo "==> Using uv (Python version from .python-version)"
    uv venv --allow-existing .venv
    python_in_venv="$(venv_python)"
    uv pip install --python "$python_in_venv" -r requirements.txt
else
    python_cmd=()
    if [[ -n "${PYTHON:-}" ]]; then
        python_cmd=("$PYTHON")
    else
        for candidate in python3.14 python3.13 python3.12 python3.11 python3 python; do
            if command -v "$candidate" >/dev/null 2>&1 &&
               "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
                python_cmd=("$candidate")
                break
            fi
        done
        if [[ ${#python_cmd[@]} == 0 ]] && command -v py >/dev/null 2>&1 &&
           py -3 -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
            python_cmd=(py -3)
        fi
    fi
    if [[ ${#python_cmd[@]} == 0 ]] ||
       ! "${python_cmd[@]}" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
        echo "Error: Python 3.11+ not found. Install uv (https://docs.astral.sh/uv/) or Python 3.11+," >&2
        echo "       or point PYTHON at a 3.11+ interpreter." >&2
        exit 1
    fi
    echo "==> Using ${python_cmd[*]} ($("${python_cmd[@]}" --version)) with venv + pip"
    "${python_cmd[@]}" -m venv .venv
    python_in_venv="$(venv_python)"
    "$python_in_venv" -m pip install --upgrade pip -q
    "$python_in_venv" -m pip install -r requirements.txt
fi

python_in_venv="$(venv_python)"
echo "==> Setup complete: $("$python_in_venv" --version) in .venv"
