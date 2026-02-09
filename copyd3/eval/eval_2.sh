# CUDA_VISIBLE_DEVICES='1' \
# python "/lamda12/matc/LIMO/eval/eval.py" \
# --model_name_or_path "/lamda12/matc/models/Qwen2.5-7B" \
# --data_name "aime" \
# --prompt_type "qwen-instruct" \
# --temperature 0.5 \
# --start_idx 0 \
# --end_idx -1 \
# --n_sampling 16 \
# --k 1 \
# --split "test" \
# --max_tokens 32000 \
# --seed 0 \
# --top_p 1 \
# --output_dir "./outputs/qwen2.5-7b-deepmath-9-5000" \
# --gpu_memory_utilization 0.90 \
# --adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b-base/deepmath_9_5000/checkpoint-1040"

# CUDA_VISIBLE_DEVICES='1' \
# python "/lamda12/matc/LIMO/eval/eval.py" \
# --model_name_or_path "/lamda12/matc/models/Qwen2.5-7B" \
# --data_name "amc" \
# --prompt_type "qwen-instruct" \
# --temperature 0.5 \
# --start_idx 0 \
# --end_idx -1 \
# --n_sampling 16 \
# --k 1 \
# --split "test" \
# --max_tokens 32000 \
# --seed 0 \
# --top_p 1 \
# --output_dir "./outputs/qwen2.5-7b-deepmath-9-5000" \
# --gpu_memory_utilization 0.90 \
# --adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b-base/deepmath_9_5000/checkpoint-1040"

CUDA_VISIBLE_DEVICES='3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/models/Qwen2.5-7B" \
--data_name "math" \
--prompt_type "qwen-instruct" \
--temperature 0 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 28000 \
--seed 0 \
--top_p 1 \
--output_dir "./outputs/qwen2.5-7b-deepmath-9-5000" \
--gpu_memory_utilization 0.90 \
--repetition_penalty 1.5 \
--adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b-base/deepmath_9_5000/checkpoint-1040"


