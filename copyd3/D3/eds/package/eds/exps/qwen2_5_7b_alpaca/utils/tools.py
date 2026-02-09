import os
import json
import argparse
import random
import torch
import numpy as np

def load_json_data(data_path):
    try:
        with open(data_path, "r") as file:
            data = json.load(file)
    except:
        with open(data_path, "r") as file:
            data = [json.loads(line) for line in file]
    return data

def save_json_data(data, data_path):
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    with open(data_path, "w") as file:
        json.dump(data, file)
        
def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    
def parse_args(args=None, transformers_args=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--random_seed", type=int, default=42)
    
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--template", type=str)
    parser.add_argument("--cutoff_len", type=int, default=2048)

    parser.add_argument("--flash_attn", type=str, default="false")
    
    parser.add_argument("--train_data_path", type=str)
    parser.add_argument("--test_data_path", type=str)
    parser.add_argument("--pkl_path", type=str)
    parser.add_argument("--budget", type=float)
    parser.add_argument("--ver", type=int)
    parser.add_argument("--coreset_path", type=str)
    parser.add_argument("--precoreset_path", type=str)
    parser.add_argument("--test_output_path", type=str)
    parser.add_argument("--test_output_path2", type=str)
    parser.add_argument("--pwe_data_path", type=str)
    parser.add_argument("--pwe_result_path", type=str)
    parser.add_argument("--test_prompt_column", type=str)
    
    parser.add_argument("--teacher_model_name_or_path", type=str)
    parser.add_argument("--teacher_template", type=str)
    parser.add_argument("--num_split", type=int)
    parser.add_argument("--data_split_path", type=str)
    parser.add_argument("--fine_model_name", type=str)

    parser.add_argument("--method", type=str, default="D3")
    

    
    args = parser.parse_args(args)
    for attr in dir(args):
        if getattr(args, attr) in ["False", "false"]:
            setattr(args, attr, False)
    set_random_seed(args.random_seed)

    if not transformers_args:
        return args
    else:
        targs = {
            "model_name_or_path": args.model_name_or_path,
            "cutoff_len": args.cutoff_len,
            "template": args.template,
            "flash_attn": args.flash_attn
        }
        return args, targs