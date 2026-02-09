#!/bin/bash
set +x

workdir=$(cd $(dirname $0); pwd)
source $workdir/exp_config.sh

ENTRY=${PWD}/main.py

if [ $# -lt 1 ]; then
    echo "[sh] >> Specify opt!"
    exit 1
fi

opt=$1

if [ ${opt} == "gen_pw_data" -o ${opt} == "pw_result" ]; then
    if [ $# -lt 2 ]; then
        echo "[sh] >> Specify opt and test!"
        exit 1
    fi
    test=$2
    for ver in ${versions[@]}; do
        if [ ${ver} -eq 100 ]; then
            continue
        fi
        args="$1 $(get_exp_args $(parse_args --ver ${ver} --test ${test}))"
        echo -e "[sh] >> python ${ENTRY}\nargs: [${args}]"
        python "${ENTRY}" ${args}
        if [ $? -ne 0 ]; then
            exit 1
        fi
    done
    exit 0
fi

if [ ${opt} == "copy_cal" ]; then
    if [ ${METHOD} != "D3" ]; then
        ver=1
        export_extra_exp_args $(parse_args --ver ${ver})
        for v in ${versions[@]}; do
            if [ ${v} -eq ${ver} -o ${ver} -eq 100  ]; then
                continue
            fi
            expv_dir="${EXP_DIR}/v${v}"
            cp -r -f ${EXPVER_DIR} ${expv_dir}
            echo "[sh] >> copy [${EXPVER_DIR}] to [${expv_dir}]"
        done
    fi
    exit 0
fi

if [ $# -lt 2 ]; then
    echo "[sh] >> Specify opt and version!"
    exit 1
fi

ver=$2

args="${opt} $(get_exp_args $(parse_args --ver ${ver}))"
echo -e "[sh] >> python ${ENTRY}\nargs: [${args}]"
python "${ENTRY}" ${args}