import os
import sys
import argparse
import json
from transformers import AutoModelForCausalLM ,AutoTokenizer
from tqdm import tqdm
import pandas as pd
from utils.tools import parse_args, load_json_data
from utils.pklreader import PKLReader
import torch
from peft import PeftModel

from metric.metrics import get_forward_result
def args_parser():
    parser = argparse.ArgumentParser(description="Select data")
    parser.add_argument("--model_path", type=str, default=r'/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0', help="Path to the base model")
    parser.add_argument("--adapter_path", type=str, default=r'/lamda12/matc/data4090/datasets/deepmath_all.json', help="Path to the adapter")
    parser.add_argument("--data_path", type=str, default=r'/lamda12/matc/data4090/datasets/deepmath_all_{}.json', help="Path to the test data")
    parser.add_argument("--ver", type=int, default=0)
    parser.add_argument("--split", type=int, default=0)
    parser.add_argument("--save_path", type=str, default=r'/lamda12/matc/data4090/datasets/D3/Qwen3_4B_Deepmath_5Epoch/ds_{}/deepmath_all_{}_0.pkl', help="Path to save the coreset data")
    return parser.parse_args()

args = args_parser()
# model_path = r'/data1/matc/models/Qwen3-8B'
# model_path = r'/lamda12/matc/data4090/models/Qwen2.5-1.5B'
model_path = r'/lamda12/matc/data4090/models/Qwen3-8B'
model_path = r'/lamda12/matc/data4090/models/Qwen3-4B/9e1b55c76f4b5bf0d14d37da8010110060f512e0'
model = AutoModelForCausalLM.from_pretrained(args.model_path,torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, args.adapter_path, torch_dtype=torch.bfloat16)
model.merge_and_unload()
model.eval().cuda()

tokenizer = AutoTokenizer.from_pretrained(args.model_path)
file_path = args.data_path.format(args.split)
def load_json_data(data_path):
    try:
        with open(data_path, "r") as file:
            data = json.load(file)
    except:
        with open(data_path, "r") as file:
            data = [json.loads(line) for line in file]
    return data
data = load_json_data(file_path)
results = []
samples = []

flag = 0
id = 0
idx = 0
save_path = args.save_path.format(args.ver, args.split)
# if os.path.exists(save_path):
#     current_data = PKLReader.read(save_path)
#     idx = len(current_data)
#     d = current_data.to_dict()
#     results = [{'id':i} | {k:d[k][i] for k in d.keys()}for i in range(idx)]
#     print(results[0])
    
for sample in tqdm(data,desc=f"Processing samples {args.split}"):
    # print(f'gpu:{args.split} id: {id} idx:{idx}')
    if id < idx:
        id += 1
        continue
    result = get_forward_result(sample, tokenizer, model, 
        max_length=16384, only_sq=flag, method='D3')
    result["id"] = id
    id += 1 
    results.append(result)
    if result["id"] % 100 == 0: 
        print(f'gpu:{args.split}  result:{result}')
    if result['id'] % 500 == 99:
        result_df = pd.DataFrame(results)
        result_df.set_index('id', inplace=True)
        PKLReader.save(result_df, save_path)
    

    
result_df = pd.DataFrame(results)
result_df.set_index('id', inplace=True)
PKLReader.save(result_df, save_path)
    

    