import os
import glob
import json
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--model_name',type=str, default="Qwen2.5-7B")
parser.add_argument('--train_name',type=str, default="bkl_d3_base_20_new_bkl_tem")
args = parser.parse_args()
def get_acc(path):
    data = []
    with open(path, 'r',encoding='utf-8') as f:
        data = [json.loads(line) for line in f.readlines()]
    acc = 0
    pass1 = 0
    for d in data:
        if d['is_correct']:
            acc += 1
        pass1 += sum(d['answers_correctness'])/len(d['answers_correctness'])
    print(f'PATH:{path}\nAcc: [{acc}] / [{len(data)}] = {acc/len(data):.4f},  Pass@1: [{pass1}] / [{len(data)}] = {pass1/len(data):.4f}\n')
    
# path_list = glob.glob(r'/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B-Instruct/bkl_20_1/*/*/*/*/*jsonl')
# path_list = glob.glob(r'/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B-Instruct/qwen2.5-7b-instruct/*/*/*/*/*jsonl')
# path_list = glob.glob(r'/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B-Instruct/qwen2.5-7b-instruct-no-template/*/*/*/*/*jsonl')
# path_list = glob.glob(r'/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B-Instruct/qwen2.5-7b-instruct-normal-template/*/*/*/*/*jsonl')
path_list = glob.glob(rf'/root/autodl-fs/outputs/D3/{args.model_name}/{args.train_name}/*/*/*/*/*jsonl')
# path_list = glob.glob(r'/lamda12/matc/data4090/outputs/D3/Qwen2.5-7B-Instruct/bkl-D3-50-no-template/*/*/*/*/*jsonl')
print(rf'/root/autodl-fs/outputs/D3/{args.model_name}/{args.train_name}/*/*/*jsonl')
for p in path_list:
    print(p)
for p in path_list:
    get_acc(p)