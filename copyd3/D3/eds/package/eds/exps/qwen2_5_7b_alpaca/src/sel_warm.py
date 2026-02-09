import os
import json
import random
import argparse
import numpy as np
from tqdm import tqdm

from ..utils.tools import parse_args, save_json_data

def main(args=None):
    args = parse_args(args=args)
    print(args.train_data_path)
    with open(args.train_data_path, "r") as f:
        data_pool = json.load(f)
    
    warmup_data_ratio = 0.01
    warmup_data_size = int(len(data_pool) * warmup_data_ratio)
    
    warmup_data = random.sample(data_pool, warmup_data_size)
    print(f"[sel_data.py] >> warmup data saved to {args.coreset_path}")
    save_json_data(warmup_data, args.coreset_path)

    if args.num_split > 1:
        data_split = np.array_split(data_pool, args.num_split)
        id_split = np.array_split(range(len(data_pool)), args.num_split)
        for p, (ids, ds) in enumerate(zip(id_split, data_split)):
            data_part = [{"id": i} | s for i, s in zip(ids.tolist(), ds.tolist())]
            save_json_data(data_part, args.data_split_path + f"{p}")
    else:
        data = [{"id": i} | s for i, s in zip([i for i in range(len(data_pool))], data_pool)]
        save_json_data(data, args.data_split_path )

    print(f"[sel_data.py] >> data split saved to {os.path.dirname(args.data_split_path)}")
    