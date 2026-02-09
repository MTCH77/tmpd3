CUDA_VISIBLE_DEVICES='2' \
python "/lamda12/matc/LIMO/eval/eval.py" \
--model_name_or_path "/lamda12/matc/models/Qwen2.5-1.5B-Instruct" \
--data_name "math" \
--prompt_type "qwen-instruct" \
--temperature 0.0 \
--start_idx 0 \
--end_idx -1 \
--n_sampling 1 \
--k 1 \
--split "test" \
--max_tokens 2048 \
--seed 0 \
--top_p 1 \
--surround_with_messages \
--gpu_memory_utilization 0.85

