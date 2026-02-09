# CUDA_VISIBLE_DEVICES='0' \
# python "/lamda12/matc/LIMO/eval/eval.py" \
# --model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
# --data_name "math" \
# --prompt_type "qwen-instruct" \
# --temperature 0.5 \
# --start_idx 0 \
# --end_idx -1 \
# --n_sampling 1 \
# --k 1 \
# --split "test" \
# --max_tokens 16384 \
# --seed 0 \
# --top_p 1 \
# --gpu_memory_utilization 0.96

# CUDA_VISIBLE_DEVICES='0' \
# python "/lamda12/matc/LIMO/eval/eval.py" \
# --model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
# --data_name "aime" \
# --prompt_type "qwen-instruct" \
# --temperature 0.5 \
# --start_idx 0 \
# --end_idx -1 \
# --n_sampling 1 \
# --k 1 \
# --split "test" \
# --max_tokens 16384 \
# --seed 0 \
# --top_p 1 \
# --gpu_memory_utilization 0.96

# CUDA_VISIBLE_DEVICES='0' \
# python "/lamda12/matc/LIMO/eval/eval.py" \
# --model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
# --data_name "amc" \
# --prompt_type "qwen-instruct" \
# --temperature 0.5 \
# --start_idx 0 \
# --end_idx -1 \
# --n_sampling 1 \
# --k 1 \
# --split "test" \
# --max_tokens 16384 \
# --seed 0 \
# --top_p 1 \
# --gpu_memory_utilization 0.96

# CUDA_VISIBLE_DEVICES='0' \
# python "/lamda12/matc/LIMO/eval/eval.py" \
# --model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
# --data_name "gpqa" \
# --prompt_type "qwen-instruct" \
# --temperature 0.5 \
# --start_idx 0 \
# --end_idx -1 \
# --n_sampling 1 \
# --k 1 \
# --split "test" \
# --max_tokens 16384 \
# --seed 0 \
# --top_p 1 \
# --gpu_memory_utilization 0.96

# CUDA_VISIBLE_DEVICES='0' \
# python "/lamda12/matc/LIMO/eval/eval.py" \
# --model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
# --data_name "olympiadbench" \
# --prompt_type "qwen-instruct" \
# --temperature 0.5 \
# --start_idx 0 \
# --end_idx -1 \
# --n_sampling 1 \
# --k 1 \
# --split "test" \
# --max_tokens 16384 \
# --seed 0 \
# --top_p 1 \
# --gpu_memory_utilization 0.96


CUDA_VISIBLE_DEVICES='0' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
--data_name "math" \
--prompt_type "qwen-instruct" \
--temperature 0.5 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 16384 \
--seed 0 \
--top_p 1 \
--output_dir  "./outputs/limo/" \
--adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b/limo/checkpoint-6135" \
--gpu_memory_utilization 0.96

CUDA_VISIBLE_DEVICES='0' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
--data_name "aime" \
--prompt_type "qwen-instruct" \
--temperature 0.5 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 16384 \
--seed 0 \
--top_p 1 \
--output_dir  "./outputs/limo/" \
--adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b/limo/checkpoint-6135" \
--gpu_memory_utilization 0.96

CUDA_VISIBLE_DEVICES='0' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
--data_name "amc" \
--prompt_type "qwen-instruct" \
--temperature 0.5 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 16384 \
--seed 0 \
--top_p 1 \
--output_dir  "./outputs/limo" \
--adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b/limo/checkpoint-6135" \
--gpu_memory_utilization 0.96

CUDA_VISIBLE_DEVICES='0' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
--data_name "gpqa" \
--prompt_type "qwen-instruct" \
--temperature 0.5 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 16384 \
--seed 0 \
--top_p 1 \
--output_dir  "./outputs/limo" \
--adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b/limo/checkpoint-6135" \
--gpu_memory_utilization 0.96

CUDA_VISIBLE_DEVICES='0' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
--data_name "olympiadbench" \
--prompt_type "qwen-instruct" \
--temperature 0.5 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 16384 \
--seed 0 \
--top_p 1 \
--adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b/limo/checkpoint-6135" \
--output_dir  "./outputs/limo" \
--gpu_memory_utilization 0.96

# CUDA_VISIBLE_DEVICES='0' \
# python "/lamda12/matc/LIMO/eval/eval.py" \
# --model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
# --data_name "math" \
# --prompt_type "qwen-instruct" \
# --temperature 0.5 \
# --start_idx 0 \
# --end_idx -1 \
# --n_sampling 1 \
# --k 1 \
# --split "test" \
# --max_tokens 16384 \
# --seed 0 \
# --top_p 1 \
# --output_dir  "./outputs/math_r1_50/" \
# --adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b/math_r1_50/checkpoint-3510" \
# --gpu_memory_utilization 0.96

# CUDA_VISIBLE_DEVICES='0' \
# python "/lamda12/matc/LIMO/eval/eval.py" \
# --model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
# --data_name "aime" \
# --prompt_type "qwen-instruct" \
# --temperature 0.5 \
# --start_idx 0 \
# --end_idx -1 \
# --n_sampling 1 \
# --k 1 \
# --split "test" \
# --max_tokens 16384 \
# --seed 0 \
# --top_p 1 \
# --output_dir  "./outputs/math_r1_50/" \
# --adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b/math_r1_50/checkpoint-3510" \
# --gpu_memory_utilization 0.96

# CUDA_VISIBLE_DEVICES='0' \
# python "/lamda12/matc/LIMO/eval/eval.py" \
# --model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
# --data_name "amc" \
# --prompt_type "qwen-instruct" \
# --temperature 0.5 \
# --start_idx 0 \
# --end_idx -1 \
# --n_sampling 1 \
# --k 1 \
# --split "test" \
# --max_tokens 16384 \
# --seed 0 \
# --top_p 1 \
# --output_dir  "./outputs/math_r1_50" \
# --adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b/math_r1_50/checkpoint-3510" \
# --gpu_memory_utilization 0.96

# CUDA_VISIBLE_DEVICES='0' \
# python "/lamda12/matc/LIMO/eval/eval.py" \
# --model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
# --data_name "gpqa" \
# --prompt_type "qwen-instruct" \
# --temperature 0.5 \
# --start_idx 0 \
# --end_idx -1 \
# --n_sampling 1 \
# --k 1 \
# --split "test" \
# --max_tokens 16384 \
# --seed 0 \
# --top_p 1 \
# --output_dir  "./outputs/math_r1_50" \
# --adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b/math_r1_50/checkpoint-3510" \
# --gpu_memory_utilization 0.96

# CUDA_VISIBLE_DEVICES='0' \
# python "/lamda12/matc/LIMO/eval/eval.py" \
# --model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
# --data_name "olympiadbench" \
# --prompt_type "qwen-instruct" \
# --temperature 0.5 \
# --start_idx 0 \
# --end_idx -1 \
# --n_sampling 1 \
# --k 1 \
# --split "test" \
# --max_tokens 16384 \
# --seed 0 \
# --top_p 1 \
# --adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b/math_r1_50/checkpoint-3510" \
# --output_dir  "./outputs/math_r1_50" \
# --gpu_memory_utilization 0.96

# CUDA_VISIBLE_DEVICES='0' \
# python "/lamda12/matc/LIMO/eval/eval.py" \
# --model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
# --data_name "math" \
# --prompt_type "qwen-instruct" \
# --temperature 0.5 \
# --start_idx 0 \
# --end_idx -1 \
# --n_sampling 1 \
# --k 1 \
# --split "test" \
# --max_tokens 16384 \
# --seed 0 \
# --top_p 1 \
# --output_dir  "./outputs/math_r1_75/" \
# --adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b/math_r1_75/checkpoint-5265" \
# --gpu_memory_utilization 0.96

# CUDA_VISIBLE_DEVICES='0' \
# python "/lamda12/matc/LIMO/eval/eval.py" \
# --model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
# --data_name "aime" \
# --prompt_type "qwen-instruct" \
# --temperature 0.5 \
# --start_idx 0 \
# --end_idx -1 \
# --n_sampling 1 \
# --k 1 \
# --split "test" \
# --max_tokens 16384 \
# --seed 0 \
# --top_p 1 \
# --output_dir  "./outputs/math_r1_75/" \
# --adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b/math_r1_75/checkpoint-5265" \
# --gpu_memory_utilization 0.96

# CUDA_VISIBLE_DEVICES='0' \
# python "/lamda12/matc/LIMO/eval/eval.py" \
# --model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
# --data_name "amc" \
# --prompt_type "qwen-instruct" \
# --temperature 0.5 \
# --start_idx 0 \
# --end_idx -1 \
# --n_sampling 1 \
# --k 1 \
# --split "test" \
# --max_tokens 16384 \
# --seed 0 \
# --top_p 1 \
# --output_dir  "./outputs/math_r1_75" \
# --adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b/math_r1_75/checkpoint-5265" \
# --gpu_memory_utilization 0.96

# CUDA_VISIBLE_DEVICES='0' \
# python "/lamda12/matc/LIMO/eval/eval.py" \
# --model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
# --data_name "gpqa" \
# --prompt_type "qwen-instruct" \
# --temperature 0.5 \
# --start_idx 0 \
# --end_idx -1 \
# --n_sampling 1 \
# --k 1 \
# --split "test" \
# --max_tokens 16384 \
# --seed 0 \
# --top_p 1 \
# --output_dir  "./outputs/math_r1_75" \
# --adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b/math_r1_75/checkpoint-5265" \
# --gpu_memory_utilization 0.96

# CUDA_VISIBLE_DEVICES='0' \
# python "/lamda12/matc/LIMO/eval/eval.py" \
# --model_name_or_path "/lamda12/matc/models/Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28" \
# --data_name "olympiadbench" \
# --prompt_type "qwen-instruct" \
# --temperature 0.5 \
# --start_idx 0 \
# --end_idx -1 \
# --n_sampling 1 \
# --k 1 \
# --split "test" \
# --max_tokens 16384 \
# --seed 0 \
# --top_p 1 \
# --adapter_name_or_path "/lamda12/matc/LIMO/train/saves/qwen2_5-7b/math_r1_75/checkpoint-5265" \
# --output_dir  "./outputs/math_r1_75" \
# --gpu_memory_utilization 0.96
# # cd /lamda12/matc/LIMO/train
# # CUDA_VISIBLE_DEVICES='0' llamafactory-cli train /lamda12/matc/LLaMA-Factory/examples/train_limo.yaml