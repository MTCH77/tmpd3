cd /lamda12/matc/code/D3/eds/package/eds/exps/qwen2_5_7b_alpaca
CUDA_VISIBLE_DEVICES='2' python test_bkl.py \
    --ver 4 \
    --split 1
CUDA_VISIBLE_DEVICES='2' python test_bkl.py \
    --ver 4 \
    --split 2
