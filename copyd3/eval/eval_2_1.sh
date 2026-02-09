CUDA_VISIBLE_DEVICES='0,1' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen2.5-1.5B" \
--data_name "math" \
--prompt_type "qwen-instruct" \
--temperature 0.5 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 4096 \
--seed 0 \
--top_p 1 \
--output_dir "/lamda12/matc/data4090/limo/Qwen2.5-1.5B" \
--gpu_memory_utilization 0.85 

CUDA_VISIBLE_DEVICES='0,1' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen2.5-1.5B" \
--data_name "math" \
--prompt_type "qwen-instruct" \
--temperature 1 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 64 \
--k 1 \
--split "test" \
--max_tokens 4096 \
--seed 0 \
--top_p 1 \
--output_dir "/lamda12/matc/data4090/limo/Qwen2.5-1.5B" \
--gpu_memory_utilization 0.85 

CUDA_VISIBLE_DEVICES='0,1' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen2.5-1.5B" \
--data_name "gpqa" \
--prompt_type "qwen-instruct" \
--temperature 1 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 64 \
--k 1 \
--split "test" \
--max_tokens 4096 \
--seed 0 \
--top_p 1 \
--output_dir "/lamda12/matc/data4090/limo/Qwen2.5-1.5B" \
--gpu_memory_utilization 0.85 

CUDA_VISIBLE_DEVICES='0,1' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen2.5-1.5B" \
--data_name "amc" \
--prompt_type "qwen-instruct" \
--temperature 1 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 64 \
--k 1 \
--split "test" \
--max_tokens 4096 \
--seed 0 \
--top_p 1 \
--output_dir "/lamda12/matc/data4090/limo/Qwen2.5-1.5B" \
--gpu_memory_utilization 0.85 

CUDA_VISIBLE_DEVICES='0,1' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen2.5-1.5B" \
--data_name "aime" \
--prompt_type "qwen-instruct" \
--temperature 1 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 64 \
--k 1 \
--split "test" \
--max_tokens 4096 \
--seed 0 \
--top_p 1 \
--output_dir "/lamda12/matc/data4090/limo/Qwen2.5-1.5B" \
--gpu_memory_utilization 0.85 

