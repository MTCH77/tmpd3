import os
import pickle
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
        print(dfs)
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