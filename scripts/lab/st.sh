#!/bin/bash
# st.sh : one-screen status of every round-3 and round-4 variant.
R=/local/weiwei/rsi
date +%H:%M:%S
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr "\n" ";"; echo
for d in $R/study-20261205-r*; do
  n=$(basename $d); tag=$(echo ${n#study-20261205-} | tr -d -)
  for pb in $d/study/*/playbook.md; do
    [ -f "$pb" ] || continue
    k=$(basename $(dirname $pb))
    echo "== ${n#study-20261205-} $k: $(tail -qn 1 $R/logs/$tag-study-$k.log 2>/dev/null | cut -c1-90) $(grep -c "kind $k finished" $R/logs/$tag-pipeline.log 2>/dev/null | sed 's/1/[exam done]/;s/0//')"
  done
done
