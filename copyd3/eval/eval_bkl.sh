cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/code/open-thoughts/saves/bkl_base_d3_20" \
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
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B/bkl_base_d3_20_normal_tem" \
--gpu_memory_utilization 0.8

cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/code/open-thoughts/saves/bkl_base_d3_20" \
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
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B/bkl_base_d3_20_normal_tem" \
--gpu_memory_utilization 0.8


cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/code/open-thoughts/saves/bkl_base_d3_20" \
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
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B/bkl_base_d3_20_normal_tem" \
--gpu_memory_utilization 0.8


cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/code/open-thoughts/saves/bkl_base_d3_20" \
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
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B/bkl_base_d3_20_normal_tem" \
--gpu_memory_utilization 0.8

cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/code/open-thoughts/saves/bkl_base_d3_20" \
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
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B/bkl_base_d3_20_bkl_tem" \
--gpu_memory_utilization 0.8

cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/code/open-thoughts/saves/bkl_base_d3_20" \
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
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B/bkl_base_d3_20_bkl_tem" \
--gpu_memory_utilization 0.8


cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/code/open-thoughts/saves/bkl_base_d3_20" \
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
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B/bkl_base_d3_20_bkl_tem" \
--gpu_memory_utilization 0.8


cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/code/open-thoughts/saves/bkl_base_d3_20" \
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
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B/bkl_base_d3_20_bkl_tem" \
--gpu_memory_utilization 0.8

cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/code/open-thoughts/saves/bkl_base_d3_50" \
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
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B/bkl_base_d3_50_normal_tem" \
--gpu_memory_utilization 0.8

cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/code/open-thoughts/saves/bkl_base_d3_50" \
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
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B/bkl_base_d3_50_normal_tem" \
--gpu_memory_utilization 0.8


cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/code/open-thoughts/saves/bkl_base_d3_50" \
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
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B/bkl_base_d3_50_normal_tem" \
--gpu_memory_utilization 0.8


cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/code/open-thoughts/saves/bkl_base_d3_50" \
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
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B/bkl_base_d3_50_normal_tem" \
--gpu_memory_utilization 0.8

cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/code/open-thoughts/saves/bkl_base_d3_50" \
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
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B/bkl_base_d3_50_bkl_tem" \
--gpu_memory_utilization 0.8

cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/code/open-thoughts/saves/bkl_base_d3_50" \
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
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B/bkl_base_d3_50_bkl_tem" \
--gpu_memory_utilization 0.8


cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/code/open-thoughts/saves/bkl_base_d3_50" \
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
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B/bkl_base_d3_50_bkl_tem" \
--gpu_memory_utilization 0.8


cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/code/open-thoughts/saves/bkl_base_d3_50" \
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
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B/bkl_base_d3_50_bkl_tem" \
--gpu_memory_utilization 0.8
