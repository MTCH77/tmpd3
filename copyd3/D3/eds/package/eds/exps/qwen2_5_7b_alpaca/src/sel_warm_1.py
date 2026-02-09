import os
import sys
import json
import random
import argparse
import numpy as np
from tqdm import tqdm
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.tools import parse_args, save_json_data

def main(args=None):
    print(args.train_data_path)
    with open(args.train_data_path, "r") as f:
        data_pool = json.load(f)
    
    warmup_data_ratio = 0.01
    warmup_data_size = int(len(data_pool) * warmup_data_ratio)
    
    warmup_data = random.sample(data_pool, warmup_data_size)
    print(f"[sel_data.py] >> warmup data saved to {args.coreset_path}")
    save_json_data(warmup_data, args.coreset_path)

def args_parser():
    parser = argparse.ArgumentParser(description="Select warmup data")
    parser.add_argument("--train_data_path", type=str, default=r'/lamda12/matc/data4090/code/open-thoughts/data/bkl_100.json', help="Path to the training data")
    parser.add_argument("--coreset_path", type=str, default=r'/lamda12/matc/data4090/datasets/D3/Qwen2_5_7B_5epoch/coresets/0/coreset.json', help="Path to save the coreset data")
    return parser.parse_args()
if __name__ == "__main__":
    args = args_parser()
    main(args)
    