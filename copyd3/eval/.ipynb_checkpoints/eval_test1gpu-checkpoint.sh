cd /root/eval
CUDA_VISIBLE_DEVICES='0' \
python "eval.py" \
--model_name_or_path "/bkl_d3_base_20_new" \
--data_name "aime" \
--prompt_type "qwen-instruct" \
--temperature 0.6 \
--surround_with_messages \
--start_idx 0 \
--end_idx -1 \
--n_sampling 4 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 42 \
--top_p 0.95 \
--output_dir "/root/autodl-fs/outputs/D3/Qwen2.5-7B/$1_normal_tem" \
--gpu_memory_utilization $2

cd /root/eval
CUDA_VISIBLE_DEVICES='0' \
python "eval.py" \
--model_name_or_path "/bkl_d3_base_20_new" \
--data_name "gpqa" \
--prompt_type "qwen-instruct" \
--temperature 0.6 \
--surround_with_messages \
--start_idx 0 \
--end_idx -1 \
--n_sampling 4 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 42 \
--top_p 0.95 \
--output_dir "/root/autodl-fs/outputs/D3/Qwen2.5-7B/$1_normal_tem" \
--gpu_memory_utilization $2




cd /root/eval
CUDA_VISIBLE_DEVICES='0' \
python "eval.py" \
--model_name_or_path "/bkl_d3_base_20_new" \
--data_name "amc" \
--prompt_type "qwen-instruct" \
--temperature 0.6 \
--surround_with_messages \
--start_idx 0 \
--end_idx -1 \
--n_sampling 4 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 42 \
--top_p 0.95 \
--output_dir "/root/autodl-fs/outputs/D3/Qwen2.5-7B/$1_normal_tem" \
--gpu_memory_utilization $2


cd /root/eval
CUDA_VISIBLE_DEVICES='0' \
python "eval.py" \
--model_name_or_path "/bkl_d3_base_20_new" \
--data_name "math" \
--prompt_type "qwen-instruct" \
--temperature 0.6 \
--surround_with_messages \
--start_idx 0 \
--end_idx -1 \
--n_sampling 4 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 42 \
--top_p 0.95 \
--output_dir "/root/autodl-fs/outputs/D3/Qwen2.5-7B/$1_normal_tem" \
--gpu_memory_utilization $2

cd /root/eval
CUDA_VISIBLE_DEVICES='0' \
python "eval.py" \
--model_name_or_path "/bkl_d3_base_20_new" \
--data_name "gpqa" \
--prompt_type "qwen-instruct" \
--temperature 0.6 \
--surround_with_messages \
--bkl_template \
--start_idx 0 \
--end_idx -1 \
--n_sampling 4 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 42 \
--top_p 0.95 \
--output_dir "/root/autodl-fs/outputs/D3/Qwen2.5-7B/$1_bkl_tem" \
--gpu_memory_utilization $2

cd /root/eval
CUDA_VISIBLE_DEVICES='0' \
python "eval.py" \
--model_name_or_path "/bkl_d3_base_20_new" \
--data_name "aime" \
--prompt_type "qwen-instruct" \
--temperature 0.6 \
--surround_with_messages \
--bkl_template \
--start_idx 0 \
--end_idx -1 \
--n_sampling 4 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 42 \
--top_p 0.95 \
--output_dir "/root/autodl-fs/outputs/D3/Qwen2.5-7B/$1_bkl_tem" \
--gpu_memory_utilization $2


cd /root/eval
CUDA_VISIBLE_DEVICES='0' \
python "eval.py" \
--model_name_or_path "/bkl_d3_base_20_new" \
--data_name "amc" \
--prompt_type "qwen-instruct" \
--temperature 0.6 \
--surround_with_messages \
--bkl_template \
--start_idx 0 \
--end_idx -1 \
--n_sampling 4 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 42 \
--top_p 0.95 \
--output_dir "/root/autodl-fs/outputs/D3/Qwen2.5-7B/$1_bkl_tem" \
--gpu_memory_utilization $2


cd /root/eval
CUDA_VISIBLE_DEVICES='0' \
python "eval.py" \
--model_name_or_path "/bkl_d3_base_20_new" \
--data_name "math" \
--prompt_type "qwen-instruct" \
--temperature 0.6 \
--surround_with_messages \
--bkl_template \
--start_idx 0 \
--end_idx -1 \
--n_sampling 4 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 42 \
--top_p 0.95 \
--output_dir "/root/autodl-fs/outputs/D3/Qwen2.5-7B/$1_bkl_tem" \
--gpu_memory_utilization $2
