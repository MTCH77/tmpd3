import os
import pickle
import json
import math
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm

class PKLReader:

    @classmethod
    def read_ds(cls, pkl_path):
        try:
            with open(pkl_path, "rb") as f:
                data = pickle.load(f)

            index_name, columns = data["index_name"], data["columns"]
            df = pd.DataFrame(columns=columns)
            
            for c in columns:
                data_col = data["data"].get(c, None)
                if isinstance(data_col, np.ndarray):
                    data_col = [row for row in tqdm(data_col, total=len(df), desc="Parsing PKL", leave=False)]
                df[c] = data_col
        except:
            raise RuntimeError("Error reading pkl.")
        
        df.set_index(index_name, inplace=True)
        return df
    
    @classmethod
    def read(cls, pkl_path):
        if os.path.exists(pkl_path):
            return cls.read_ds(pkl_path)

        dfs = []
        pkl_dir = os.path.dirname(pkl_path)
        pkl_name = os.path.basename(pkl_path)
        for pkl_split_name in os.listdir(pkl_dir):
            if pkl_split_name.startswith(pkl_name):
                pkl_split_path = os.path.join(pkl_dir, pkl_split_name)
                dfs.append(cls.read_ds(pkl_split_path))
        df = pd.concat(dfs)
        df = df.sort_index()
        return df
    
    @classmethod
    def save(cls, df: pd.DataFrame, pkl_path):
        if len(df) == 0: return
        index_name = df.index.name
        df.reset_index(inplace=True)
        data = {
            "index_name": index_name,
            "columns": df.columns.tolist(),
            "data": {}
        }
        for c in df.columns:
            data_col = df[c].tolist()
            if isinstance(data_col[0], torch.Tensor):
                data_col = torch.stack(data_col).cpu()
                if data_col.dtype == torch.bfloat16:
                    data_col = data_col.to(torch.float)
                data_col = data_col.numpy()
            elif isinstance(data_col[0], np.ndarray):
                data_col = np.stack(data_col)
            data["data"][c] = data_col
        
        if os.path.isdir(pkl_path):
            pkl_path = os.path.join(pkl_path, "default_save.pkl")
        if not pkl_path.endswith(".pkl"):
            pkl_path = f"{pkl_path}.pkl"

        os.makedirs(os.path.dirname(pkl_path), exist_ok=True)

        with open(pkl_path, "wb") as f:
            pickle.dump(data, f)

file_path = r'/lamda12/matc/data4090/code/open-thoughts/data/bkl_100_teacher.json'
with open(file_path,'r',encoding='utf-8') as f:
    data = json.load(f)

idx = 0
new_data = []
for item in data:
    tmp_item = item
    tmp_item["id"] = idx
    prob = np.exp(np.array([tmp_item['1'],tmp_item['2'],tmp_item['3'],tmp_item['4'],tmp_item['5']])/2)
    prob = prob / sum(prob)
    score_list = np.array([i for i in range(1,6)])
    tmp_item['prob'] = prob
    tmp_item['score'] = sum(prob * score_list)/5
    tmp_item['score_uncertainty']  = sum(prob * score_list) * (0.5 + np.power(np.max(prob),0.5)/2) /5
    new_data.append(tmp_item)
    # if idx == 0:
    #     print(tmp_item)
    idx += 1
def plot(data,save_path,name = ""):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8,6))
    plt.hist(data, bins = 100)
    plt.title(name)
    plt.xlabel('score')
    plt.ylabel('num')
    plt.savefig(save_path)
plot([i['score'] for i in new_data], '/lamda12/matc/data4090/datasets/D3/Qwen2_5_7B/info/bkl_100_teacher_score.png','score')
plot([i['score_uncertainty'] for i in new_data],'/lamda12/matc/data4090/datasets/D3/Qwen2_5_7B/info/bkl_100_teacher_score_uncertainty.png', 'score_uncertainty')
# test1 = np.array([[i/10, 1-i/10]for i in range(10)])
score_list = []
for d in new_data[100:120]:
    print(d['score'],d['score_uncertainty'])
    print(d['prob'])
result_df = pd.DataFrame(new_data)
result_df.set_index('id', inplace=True)
save_path = '/lamda12/matc/data4090/code/open-thoughts/data/bkl_100_teacher.pkl'
PKLReader.save(result_df, save_path)