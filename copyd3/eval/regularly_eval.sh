# while true; do
#     current_time=$(date +"%H:%M")
#     if [ "$current_time" = "03:50" ]; then
bash /lamda12/matc/LIMO/eval/eval_1.sh > /lamda12/matc/LIMO/eval/output.txt
cd /lamda12/matc/LIMO/train
CUDA_VISIBLE_DEVICES='2,3' llamafactory-cli train /lamda12/matc/LLaMA-Factory/examples/train_limo.yaml

#         # 防止在 03:00 这一分钟内重复执行，等待一分钟
#         break
#     fi
#     # 每秒检查一次时间
#     sleep 1
# done