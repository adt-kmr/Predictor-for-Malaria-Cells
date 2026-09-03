#!/usr/bin/env bash
# The whole pipeline in dependency order, for running inside the container.
#
# Used by the detached `docker run` that drives the long jobs; run.ps1 is the equivalent
# entry point from PowerShell. train_resnet50.py is deliberately not here -- it is a
# multi-hour training run and every step below only reads the model it produces.
set -o pipefail
cd /work/final
python check_format_strings.py || exit 1

for s in step1_collect_models step2_evaluate step3_mcdropout step4_xai step5_tinyml step5b_int8_diagnosis step6_figures make_readme; do
    echo ""
    echo "############ ${s} ############"
    python "${s}.py" 2>&1 | tee "reports/${s}_log.txt"
    code=${PIPESTATUS[0]}
    if [ "${code}" -ne 0 ]; then
        echo "!!!! ${s} failed with exit ${code}; see reports/${s}_log.txt"
        exit "${code}"
    fi
done
echo ""
echo "############ pipeline complete ############"
