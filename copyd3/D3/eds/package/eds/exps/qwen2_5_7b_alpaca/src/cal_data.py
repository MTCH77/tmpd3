import os
import json
import torch
import argparse
from tqdm import tqdm
import pandas as pd

from src.llmtuner.data import get_template_and_fix_tokenizer
from src.llmtuner.model import load_model_and_tokenizer
from src.llmtuner.hparams import get_eval_args, get_infer_args

from ..utils.tools import parse_args, load_json_data
from ..utils.pklreader import PKLReader
from ..metric.metrics1 import get_forward_result
    
def main(args=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    args, targs = parse_args(args=args, transformers_args=True)
    if args.ver == 0:
        targs["model_name_or_path"] = args.teacher_model_name_or_path
        targs["template"] = args.teacher_template

    model_args, data_args, finetuning_args, generating_args = get_infer_args(targs)
    print(f"\nmodel_args:{model_args}")
    print(f"\ndata_args:{data_args}")
    print(f"\nfinetuning_args:{finetuning_args}")
    model, tokenizer, _ = load_model_and_tokenizer(model_args, finetuning_args, is_trainable=False)
    get_template_and_fix_tokenizer(tokenizer, data_args)
    
    model.to(device)
    
    data = load_json_data(args.data_split_path)

    results = []
    for sample in tqdm(data):
        result = get_forward_result(sample, tokenizer, model, 
            max_length=data_args.cutoff_len, only_sq=(args.ver==0), method=args.method)
        result["id"] = sample["id"]
        results.append(result)
        if result["id"] % 100 == 0: 
            print(result)
    
    result_df = pd.DataFrame(results)
    result_df.set_index('id', inplace=True)
    PKLReader.save(result_df, args.pkl_path)
        