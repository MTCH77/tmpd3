#!/bin/bash
set +x

workdir=$(cd $(dirname $0); pwd)
source $workdir/config.sh
source $workdir/exp_config.sh

if [ $# -lt 2 ]; then
    echo "[sh] >> Specify opt and test!"
    exit 1
fi
opt=$1
test=$2

WORLD_SIZE=1
BATCH_SIZE=4

for ver in ${versions[@]}; do
    export_extra_exp_args $(parse_args --ver ${ver} --test ${test})
    JOB_NAME="${EXP_NAME}_v${ver}_${TEST_DATA}_${opt}"
    
    if [ ${opt} == "test" ]; then
        CUTOFF_LEN=2048
        MAX_NEW_TOKENS=512
        MODEL_NAME=${FINE_MODEL_NAME}
        TEMPLATE=${TRAIN_TEMPLATE}
        INPUTS=${TEST_DATA_PATH}
        OUTPUTS=${TEST_OUTPUT_PATH}
        PROMPT_COLUMN=${TEST_PROMPT_COLUMN}
    elif [ ${opt} == "pweval" ]; then
        if [ ${ver} -eq 100 ]; then
            continue
        fi
        CUTOFF_LEN=4096
        MAX_NEW_TOKENS=10
        MODEL_NAME=${EVAL_MODEL_NAME}
        TEMPLATE=${EVAL_TEMPLATE}
        INPUTS=${PWE_DATA_PATH}
        OUTPUTS=${PWE_RESULT_PATH}
        PROMPT_COLUMN=${EVAL_PROMPT_COLUMN}
    else
        exit 1
    fi

    args="--model_name_or_path=${MODEL_NAME} \
        --batch_size=${BATCH_SIZE} \
        --template=${TEMPLATE} \
        --load_from=file \
        --do_sample\
        --temperature=1.0 \
        --top_p=0.8 \
        --top_k=100 \
        --seed=43 \
        --cutoff_len=${CUTOFF_LEN} \
        --max_new_tokens=${MAX_NEW_TOKENS} \
        --infer_mode=default \
        --inputs=${INPUTS} \
        --outputs=${OUTPUTS}\
        --prompt_column=${PROMPT_COLUMN}"


    if [ -n "${LORA_CKPT}" ]; then
        args="$args --adapter_name_or_path=$LORA_CKPT"
    fi

    job_args=""

    echo -e "[job] >> generate.py [${opt}]\n args: [${args} ${job_args}]"
    run_job "${args}" "${job_args}"
    sleep 3
done