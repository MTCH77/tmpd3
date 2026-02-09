cd LLaMA-Factory
echo $1
CUDA_VISIBLE_DEVICES='0,1,2,3,4,5' llamafactory-cli train /root/myfile/$1.yaml
if [ $? -eq 0 ]; then
    rm -r /root/autodl-tmp/saves/Qwen2.5-7B/$1/checkpoint-*
    cd /root/eval
    CUDA_VISIBLE_DEVICES='0,1,2,3,4,5' bash eval_.sh $1 0.94
    python get_acc.py --train_name "$1*"
fi
