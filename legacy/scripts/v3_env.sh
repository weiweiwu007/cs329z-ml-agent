# Source on the two-L4 project VM, from the V3 checkout.
export PYTHONPATH="$PWD/src:/home/ml-agent/.venv/lib/python3.13/site-packages"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="$PWD/.matplotlib"
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export RSI_REASONING_EFFORT=
V3_PY=/home/rsi-python-runtime/cpython-3.13.13-linux-x86_64-gnu/bin/python3.13
V3_PROTOCOL="$PWD/configs/study/v3-plan-screen-20261123.json"
V3_ROOT="$PWD/studies/v3-plan-screen-20261123"
