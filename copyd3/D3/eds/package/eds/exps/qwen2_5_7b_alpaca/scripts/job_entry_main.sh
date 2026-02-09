#!/bin/bash
# args: entry_opt version

set +x

workdir=$(cd $(dirname $0); pwd)
source $workdir/config.sh
source $workdir/exp_config.sh

WORLD_SIZE=1
ENTRY=${PWD}/main.py

if [ $# -ne 2 ]; then
    echo "[sh] >> Specify opt and version!"
    exit 1
fi
opt=$1
ver=$2

job_task() {
    JOB_NAME=$2
    args=$3
    job_args="0"


    run_job "${args}" "${job_args}"
}


if [ ${opt} == "cal_data" ]; then
    for ((sp=0; sp<NUM_SPLIT; sp++)); do
        JOB_NAME="${EXP_NAME}_${opt}_v${ver}_sp${sp}"
        args="${opt} $(get_exp_args $(parse_args --ver ${ver} --sp ${sp}))"
        echo -e "[job] >> python ${ENTRY}\nargs: [${args}]\n"
        job_task "${opt}" "${JOB_NAME}" "${args}"
        sleep 3
    done
    exit 0
fi

JOB_NAME="${EXP_NAME}_${opt}_v${ver}"
args="${opt} $(get_exp_args $(parse_args --ver ${ver}))"
echo -e "[job] >> python ${ENTRY}\nargs: [${args}]\n"
job_task "${opt}" "${JOB_NAME}" "${args}"

