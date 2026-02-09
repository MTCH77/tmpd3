#!/bin/bash
# args: version fine
set +x

workdir=$(cd $(dirname $0); pwd)
source $workdir/config.sh
source $workdir/exp_config.sh


WORLD_SIZE=4

MAX_STEPS=-1
CUTOFF_LEN=2048
WARMUP_RATIO=0.03
BATCH_SIZE=128
BATCH_PER_DEVICE=8
LOGGING_STEPS=0.1

fine=$1

for ver in ${versions[@]}; do
    if [ ${ver} -eq 100 ]; then
        continue
    fi
    export_extra_exp_args $(parse_args --ver ${ver})
    JOB_NAME="${EXP_NAME}_v${ver}_train"
    MODEL_NAME_OR_PATH=${TRAIN_MODEL_NAME}
    FILE_NAME=${PRECORESET_PATH}
    SAVE_MODEL=${FINE_MODEL_NAME}
    LR=2e-5
    EPOCHS=3
    LR_SCHEDULER="cosine"

    if [ -e "${FILE_NAME}" ]; then
        echo "Found train file: [${FILE_NAME}]"
    else
        echo "No train file: [${FILE_NAME}]"
        exit
    fi

    TRACKER_PROJECT_NAME="${EXP_NAME}"

    args="--stage sft \
        --model_name_or_path=${MODEL_NAME_OR_PATH} \
        --do_train \
        --file_name=${FILE_NAME} \
        --prompt=${TRAIN_PROMPT_COLUMN} \
        --query=${TRAIN_QUERY_COLUMN} \
        --response=${TRAIN_RESPONSE_COLUMN} \
        --template=${TRAIN_TEMPLATE} \
        --finetuning_type full \
        --output_dir=local/tmp/ckpt_save_path/ \
        --overwrite_cache \
        --per_device_train_batch_size=${BATCH_PER_DEVICE} \
        --gradient_accumulation_steps=$((BATCH_SIZE/(BATCH_PER_DEVICE * WORLD_SIZE))) \
        --lr_scheduler_type=${LR_SCHEDULER} \
        --logging_steps=${LOGGING_STEPS} \
        --save_strategy=steps \
        --save_steps=0.999999 \
        --num_train_epochs=${EPOCHS} \
        --learning_rate=${LR} \
        --warmup_ratio=${WARMUP_RATIO} \
        --cutoff_len=${CUTOFF_LEN} \
        --preprocessing_num_workers=8 \
        --dataloader_num_workers=4 \
        --plot_loss \
        --report_to=ml_tracker \
        --deepspeed=scripts/ds_zero2.json \
        --bf16"

    job_args=""

    if [ -n "${TRACKER_PROJECT_NAME}" ]; then
        job_args="${job_args} --tracker_project_name=${TRACKER_PROJECT_NAME}"
    fi

    echo -e "[job] >> train.py\n args: [${args} ${job_args}]"

    run_job "${args}" "${job_args}"
done