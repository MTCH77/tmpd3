cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0" \
--data_name "gpqa" \
--prompt_type "qwen-instruct" \
--temperature 0.7 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 0 \
--top_p 0.95 \
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen3_4B/qwen3_32k_1" \
--gpu_memory_utilization 0.85 

cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0" \
--data_name "aime" \
--prompt_type "qwen-instruct" \
--temperature 0.7 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 0 \
--top_p 0.95 \
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen3_4B/qwen3_32k_1" \
--gpu_memory_utilization 0.85 


cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0" \
--data_name "amc" \
--prompt_type "qwen-instruct" \
--temperature 0.7 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 0 \
--top_p 0.95 \
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen3_4B/qwen3_32k_1" \
--gpu_memory_utilization 0.85 


cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0" \
--data_name "math" \
--prompt_type "qwen-instruct" \
--temperature 0.7 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 0 \
--top_p 0.95 \
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen3_4B/qwen3_32k_1" \
--gpu_memory_utilization 0.85 

cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0" \
--data_name "gpqa" \
--prompt_type "qwen-instruct" \
--temperature 0.7 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 0 \
--top_p 0.95 \
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen3_4B/qwen3_32k_2" \
--gpu_memory_utilization 0.85 

cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0" \
--data_name "aime" \
--prompt_type "qwen-instruct" \
--temperature 0.7 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 0 \
--top_p 0.95 \
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen3_4B/qwen3_32k_2" \
--gpu_memory_utilization 0.85 


cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0" \
--data_name "amc" \
--prompt_type "qwen-instruct" \
--temperature 0.7 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 0 \
--top_p 0.95 \
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen3_4B/qwen3_32k_2" \
--gpu_memory_utilization 0.85 


cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0" \
--data_name "math" \
--prompt_type "qwen-instruct" \
--temperature 0.7 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 0 \
--top_p 0.95 \
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen3_4B/qwen3_32k_2" \
--gpu_memory_utilization 0.85 

cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0" \
--data_name "gpqa" \
--prompt_type "qwen-instruct" \
--temperature 0.7 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 0 \
--top_p 0.95 \
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen3_4B/qwen3_32k_3" \
--gpu_memory_utilization 0.85 

cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0" \
--data_name "aime" \
--prompt_type "qwen-instruct" \
--temperature 0.7 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 0 \
--top_p 0.95 \
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen3_4B/qwen3_32k_3" \
--gpu_memory_utilization 0.85 


cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0" \
--data_name "amc" \
--prompt_type "qwen-instruct" \
--temperature 0.7 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 0 \
--top_p 0.95 \
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen3_4B/qwen3_32k_3" \
--gpu_memory_utilization 0.85 


cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0" \
--data_name "math" \
--prompt_type "qwen-instruct" \
--temperature 0.7 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 0 \
--top_p 0.95 \
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen3_4B/qwen3_32k_3" \
--gpu_memory_utilization 0.85 

cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0" \
--data_name "gpqa" \
--prompt_type "qwen-instruct" \
--temperature 0.7 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 0 \
--top_p 0.95 \
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen3_4B/qwen3_32k_4" \
--gpu_memory_utilization 0.85 

cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0" \
--data_name "aime" \
--prompt_type "qwen-instruct" \
--temperature 0.7 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 0 \
--top_p 0.95 \
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen3_4B/qwen3_32k_4" \
--gpu_memory_utilization 0.85 


cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0" \
--data_name "amc" \
--prompt_type "qwen-instruct" \
--temperature 0.7 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 0 \
--top_p 0.95 \
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen3_4B/qwen3_32k_4" \
--gpu_memory_utilization 0.85 


cd /lamda12/matc/LIMO/eval
CUDA_VISIBLE_DEVICES='0,1,2,3' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0" \
--data_name "math" \
--prompt_type "qwen-instruct" \
--temperature 0.7 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 32768 \
--seed 0 \
--top_p 0.95 \
--output_dir "/lamda12/matc/data4090/outputs/D3/Qwen3_4B/qwen3_32k_4" \
--gpu_memory_utilization 0.85 











