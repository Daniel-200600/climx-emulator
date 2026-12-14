#!/usr/bin/env bash
# Usage: ./make_push.sh <val|final|val2|final2> <K list, e.g. 40,80,120>
set -euo pipefail
name=$1; ks=$2; mode=${name%[0-9]}
d=kaggle/$name
code=$(python -c "import json;print(json.load(open('$d/kernel-metadata.json'))['code_file'])")
sed -e "s/__MODE__/$mode/" -e "s/__KS__/$ks/" -e "s/__VS__/${3:-0}/" -e "s/__LAM__/${4:-0}/" kernel/climx_analog.py > "$d/$code"
kaggle kernels push -p "$d"
