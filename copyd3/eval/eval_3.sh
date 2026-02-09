
cd /lamda12/matc/LIMO/train
# CUDA_VISIBLE_DEVICES='2,3' llamafactory-cli train /lamda12/matc/LLaMA-Factory/examples/train_limo.yaml

CUDA_VISIBLE_DEVICES='2,3' llamafactory-cli train /lamda12/matc/LLaMA-Factory/examples/train_math_r1_25.yaml

CUDA_VISIBLE_DEVICES='2,3' llamafactory-cli train /lamda12/matc/LLaMA-Factory/examples/train_math_r1_50.yaml

CUDA_VISIBLE_DEVICES='2,3' llamafactory-cli train /lamda12/matc/LLaMA-Factory/examples/train_math_r1_75.yaml

CUDA_VISIBLE_DEVICES='1,2' llamafactory-cli train /lamda12/matc/LLaMA-Factory/examples/train_deepmath_7.yaml
