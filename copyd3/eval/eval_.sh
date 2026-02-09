cd /root/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "eval.py" \
--model_name_or_path "/root/autodl-tmp/saves/Qwen2.5-7B/$1" \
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
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "eval.py" \
--model_name_or_path "/root/autodl-tmp/saves/Qwen2.5-7B/$1" \
--data_name "aime" \
--prompt_type "qwen-instruct" \
--temperature 0.6 \
--surround_with_messages \
--start_idx 0 \
--end_idx -1 \
--n_sampling 8 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 42 \
--top_p 0.95 \
--output_dir "/root/autodl-fs/outputs/D3/Qwen2.5-7B/$1_normal_tem" \
--gpu_memory_utilization $2


cd /root/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "eval.py" \
--model_name_or_path "/root/autodl-tmp/saves/Qwen2.5-7B/$1" \
--data_name "amc" \
--prompt_type "qwen-instruct" \
--temperature 0.6 \
--surround_with_messages \
--start_idx 0 \
--end_idx -1 \
--n_sampling 8 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 42 \
--top_p 0.95 \
--output_dir "/root/autodl-fs/outputs/D3/Qwen2.5-7B/$1_normal_tem" \
--gpu_memory_utilization $2


cd /root/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "eval.py" \
--model_name_or_path "/root/autodl-tmp/saves/Qwen2.5-7B/$1" \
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
