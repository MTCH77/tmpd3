#!/bin/bash
set +x

RANDOM_SEED=43

dir=$(cd "$(dirname "$0")"/.. && pwd)
PWD="eds${dir#*/eds}"

METHOD="D3"

EXP_NAME="Qwen3-4B-deepmath-test"
export EXP_DIR="/lamda12/matc/d3output/${EXP_NAME}"


ORIGIN_MODEL_NAME="/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0"
TRAIN_TEMPLATE="qwen"

TEACHER_MODEL_NAME="/lamda12/matc/data4090/models/Qwen3-8B"
TEACHER_TEMPLATE="qwen"

EVAL_MODEL_NAME="/lamda12/matc/data4090/models/Qwen3-8B"
EVAL_TEMPLATE="qwen"
EVAL_SYSTEM_COLUMN="system_prompt"

EVAL_PROMPT_COLUMN="user_prompt"

DATASET_DIR="/lamda12/matc/data4090/datasets"
# TRAIN_DATA="alpaca/alpaca_data_en_52k"
TRAIN_DATA="deepmath_all"
# TRAIN_DATA="WizardLM/alpaca_evol_instruct_70k"
TRAIN_DATA_PATH="${DATASET_DIR}/${TRAIN_DATA}.json"
TRAIN_PROMPT_COLUMN="instruction"
TRAIN_QUERY_COLUMN="input"
TRAIN_RESPONSE_COLUMN="output"
# echo "${TRAIN_DATA_PATH} "
# echo "${DATASET_DIR}/${TRAIN_DATA}.json"
# echo "${DATASET_DIR}"
# echo "${TRAIN_DATA}"
# TEST_DATA="WizardLM/WizardLM_testset"
# TEST_DATA="self-instruct/self-instruct_test"
declare -A TEST_DATAS=(
        # [wizard]="WizardLM/WizardLM_testset"
        # [sinstruct]="self-instruct/self-instruct_test"
        # [vicuna]="vicuna/vicuna_test"
        # [koala]="koala/koala_test"
        # [lima]="lima/lima_test"
        # [alpaca_eval]="alpaca_eval/inference"
        [alpaca_eval]="alpaca_eval"
)
TEST_PROMPT_COLUMN="Instruction"

declare -A WARMUP_MODEL=(
        [alpaca/alpaca_data_en_52k]=
        [alpaca/alpaca_gpt4_data_en]=
        [WizardLM/alpaca_evol_instruct_70k]=
)
declare -A V100_FINE_MODEL=(
        [alpaca/alpaca_data_en_52k]=
        [alpaca/alpaca_gpt4_data_en]=
        [WizardLM/alpaca_evol_instruct_70k]=
)

# budgets=(0.05 0.10 0.15 0.20 0.25 0.30 1.00)
NUM_SPLIT=1
DATA_SPLIT_NAME="${EXP_DIR}/ds/data.json"

BUDGET=0.05
num_ver=4
versions=($(seq 1 $num_ver))
versions+=(100)

parse_args() {
    local ver=0
    local test="alpaca_eval"
    local sp
    
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --ver) ver=$2; shift 2;;
            --test) test=$2; shift 2;;
            --sp) sp=$2; shift 2;;
            *) echo "Unknown args: $1"; return 1;;
        esac
    done
    echo "${ver} ${test} ${sp}"
}

export_extra_exp_args() {
    local ver=$1
    local test=$2
    local sp=$3
    TEST_DATA=${TEST_DATAS[$test]}
## Insert
    # echo ${TEST_DATAS} %%%
    # echo $test %%%
    # echo TEST_DATA
    export EXPVER_DIR="${EXP_DIR}/v${ver}"
    export EXPVEROUT_DIR="${EXPVER_DIR}/output"
    
    export WARMUP_MODEL_NAME="model.${EXP_NAME}/version=v0"
    if [[ ${METHOD} == D3* && ${METHOD} != D3W4 ]]; then
        if [ ${ver} == 0 ]; then
            export TRAIN_MODEL_NAME=${ORIGIN_MODEL_NAME}
        else
            export TRAIN_MODEL_NAME="model.${EXP_NAME}/version=v$((ver - 1))"
        fi
        export SAVE_MODEL_NAME="model.${EXP_NAME}/version=v${ver}"
        export FINE_MODEL_NAME="model.${EXP_NAME}/version=v${ver}fine"
    else
        export TRAIN_MODEL_NAME=${WARMUP_MODEL[$TRAIN_DATA]}
        export SAVE_MODEL_NAME="model.${EXP_NAME}/version=v${ver}"
        export FINE_MODEL_NAME="model.${EXP_NAME}/version=v${ver}fine"
        if [ ${ver} == 100 ]; then
            export FINE_MODEL_NAME=${V100_FINE_MODEL[$TRAIN_DATA]}
        fi
    fi

    export CORESET_PATH="${EXPVER_DIR}/coreset.json"
    export PRECORESET_PATH="${EXPVER_DIR}/precoreset.json"
    export PKL_PATH="${EXPVER_DIR}/td_result.pkl"
    export TEST_DATA_PATH="${DATASET_DIR}/${TEST_DATA}.json"
    export TEST_OUTPUT_PATH="${EXPVEROUT_DIR}/${TEST_DATA}.json"
    export TEST_OUTPUT_PATH2="${EXP_DIR}/v100/output/${TEST_DATA}.json"
    export PWE_DATA_PATH="${EXPVEROUT_DIR}/${TEST_DATA}_pwe.json"
    export PWE_RESULT_PATH="${EXPVEROUT_DIR}/${TEST_DATA}_pwe_result.json"
    export DATA_SPLIT_PATH="${DATA_SPLIT_NAME}"


    if [ -n ${sp} ]; then
        export DATA_SPLIT_PATH="${DATA_SPLIT_NAME}${sp}"
        export PKL_PATH="${PKL_PATH}${sp}"
    fi
} 
get_exp_args() {
    local ver=$1
    local test=$2
    local sp=$3
    export_extra_exp_args ${ver} ${test} ${sp}
    exp_args=(
        "--random_seed=${RANDOM_SEED}"
        "--model_name_or_path=${TRAIN_MODEL_NAME}"
        "--template=${TRAIN_TEMPLATE}"
        "--train_data_path=${TRAIN_DATA_PATH}"
        "--test_data_path=${TEST_DATA_PATH}"
        "--pkl_path=${PKL_PATH}"
        "--budget=${BUDGET}"
        "--ver=${ver}"
        "--coreset_path=${CORESET_PATH}"
        "--precoreset_path=${PRECORESET_PATH}"
        "--test_output_path=${TEST_OUTPUT_PATH}"
        "--test_output_path2=${TEST_OUTPUT_PATH2}"
        "--pwe_data_path=${PWE_DATA_PATH}"
        "--pwe_result_path=${PWE_RESULT_PATH}"
        "--test_prompt_column=${TEST_PROMPT_COLUMN}"
        "--teacher_model_name_or_path=${TEACHER_MODEL_NAME}"
        "--teacher_template=${TEACHER_TEMPLATE}"
        "--num_split=${NUM_SPLIT}"
        "--data_split_path=${DATA_SPLIT_PATH}"
        "--fine_model_name=${FINE_MODEL_NAME}"
        "--method=${METHOD}"
    )
    exp_args="${exp_args[@]}"
    
    echo "${exp_args}"
}

run_job() {
    args=$1
    job_args=$2
    lockfile="job.lock"
    set -o noclobber
    while :; do
        if [ -f "${lockfile}" ]; then
            echo "[job] >> Lockfile ${lockfile} exists, waiting 5s..."
            sleep 5
            continue
        else
            {
                > ${lockfile}
            } || {
                echo "[job] >> Failed to create lockfile ${lockfile}. Waiting 5s..."
                sleep 5
                continue
            }
            echo "[job] >> Lockfile ${lockfile} created successfully."
            echo "[job] >> Running job with args: ${args}    ${job_args}"
            # job run job --user_params="${args}"  $job_args
            python 
            job_return_code=$?
            rm ${lockfile}
            echo -e "[job] >> Lockfile ${lockfile} removed. \n"
            break
        fi
    done
    set +o noclobber
    if [ ! $job_return_code -eq 0 ]; then
        exit 1
    fi
}


