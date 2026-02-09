import os
import sys
import json
import torch
import random
import argparse
import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import MinMaxScaler

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print("ADD PATH >> ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.tools import parse_args, load_json_data, save_json_data
from utils.pklreader import PKLReader

# device = "cuda" if torch.cuda.is_available() else "cpu"
device = "cpu"

def distance(A, B, normlized=True, method="Euclidean"):
    if method == "Euclidean":
        squared_norm_A = (A**2).sum(dim=1, keepdim=True)
        squared_norm_B = (B**2).sum(dim=1, keepdim=True)
        squared_distances = squared_norm_A + squared_norm_B.t() - 2 * A @ B.t()
        squared_distances = torch.clamp(squared_distances, min=0.0)
        distances = squared_distances.sqrt()
    elif method == "Cosine":
        A_norm = A / A.norm(dim=1, keepdim=True)
        B_norm = B / B.norm(dim=1, keepdim=True)
        cosine_similarity = A_norm @ B_norm.t()
        cosine_similarity = torch.clamp(cosine_similarity, min=0.0, max=1.0)
        distances = 1 - cosine_similarity
    
    if normlized:
        distances = (distances - distances.min()) / (distances.max() - distances.min())
    return distances

def weighted_greedy_coreset_selection(scores, positions, target_nums=0, used_ids=[], random_in_topk=1):
    scores, positions = torch.from_numpy(scores).to(device), torch.from_numpy(np.stack(positions)).to(device)
    all_distances = distance(positions, positions, method="Cosine")
    top_values = []
    
    if not used_ids:
        coreset_ids = [random.randint(0, scores.shape[0])]
        min_distances = torch.full_like(scores, torch.inf)
    else:
        coreset_ids = []
        min_distances = torch.min(all_distances[torch.tensor(used_ids)], dim=0).values
        weight_scores = scores * min_distances
        top_values.append(weight_scores.max().cpu().item())
        topk_ids = weight_scores.topk(random_in_topk).indices.cpu().tolist()
        coreset_ids.append(topk_ids[0] if random_in_topk == 1 else random.choice(random_in_topk))
    
    for _ in tqdm(range(1, target_nums)):
        last_coreset_ids = coreset_ids[-1]
        new_distance = all_distances[last_coreset_ids]
        min_distances = torch.minimum(min_distances, new_distance)
        weight_scores = scores * min_distances
        top_values.append(weight_scores.max().cpu().item())
        topk_ids = weight_scores.topk(random_in_topk).indices.cpu().tolist()
        coreset_ids.append(topk_ids[0] if random_in_topk == 1 else random.choice(random_in_topk))
        
    print("[sel_data.py] >> top values: {}".format(top_values[::len(top_values)//10]))
    
    return coreset_ids

def selection_D3(args):
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.teather_pkl_path)
    result_hard = PKLReader.read(args.hard_pkl_path) ## 
    result["teacher_score_q"] = result_teacher["score"] ## 
    result["hard_score_q"] = result_teacher["hard"] ## 
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.dropna(subset=['l'], inplace=True)

    used_samples, precoreset_data = [], []
    for v in range(1, args.ver):
        v_coreset_path = args.coreset_path.replace(fr"/{args.ver}/", fr"/{v}/")
        coreset_v = load_json_data(v_coreset_path)
        for sample in coreset_v:
            if not sample["sq_data"]:
                precoreset_data.append(sample)
                used_samples.append(sample["id"])
    
    scores_t = result["score_t"].to_numpy()
    positions  = result["embedding"].to_numpy()
    scores_q = result["teacher_score_q"].to_numpy()
    scores_hard = result["hard_score_q"].to_numpy()

    scores = scores_t * scores_q * scores_hard

    target_nums = int(len(data_pool) * args.ver * args.budget) - len(used_samples)
    print(f">> Greedy selection [{args.budget}: {target_nums}] ..")
    
    used_ids = result.index.get_indexer(used_samples).tolist()
    selected_ids = weighted_greedy_coreset_selection(scores, positions, target_nums=target_nums, used_ids=used_ids)

    coreset_data = []
    for id, sample in zip(result.iloc[selected_ids].index.tolist(), result.iloc[selected_ids]["text"].tolist()):
        coreset_data.append({"id": id, "sq_data": False} | sample)

    overlap = set(used_samples) & set(result.iloc[selected_ids].index.tolist())
    print(f"overlap >> {len(overlap)} ({len(used_samples)}, {target_nums})")

    precoreset_data.extend(coreset_data)

    return coreset_data, precoreset_data

def selection_D3w(args):
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.pkl_path.replace(f"v{args.ver}", "v0"))
    result["teacher_score_q"] = result_teacher["score_q"]
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.dropna(subset=['l'], inplace=True)

    used_samples, precoreset_data = [], []
    for v in range(1, args.ver):
        v_coreset_path = args.coreset_path.replace(f"v{args.ver}", f"v{v}")
        coreset_v = load_json_data(v_coreset_path)
        for sample in coreset_v:
            if not sample["sq_data"]:
                precoreset_data.append(sample)
                used_samples.append(sample["id"])
    
    scores_t = result["score_t"].to_numpy()
    positions  = result["embedding"].to_numpy()
    scores_q = result["teacher_score_q"].to_numpy()

    target_nums = int(len(data_pool) * args.ver * args.budget) - len(used_samples)
    print(f">> Greedy selection [{args.budget}: {target_nums}] ..")
    used_ids = result.index.get_indexer(used_samples).tolist()

    if args.method == "D3W1":
        scores = scores_t * scores_q
        scores[used_ids] = 0
        selected_ids = torch.tensor(scores).to(device).topk(target_nums).indices.cpu().tolist()
    
    coreset_data = []
    for id, sample in zip(result.iloc[selected_ids].index.tolist(), result.iloc[selected_ids]["text"].tolist()):
        coreset_data.append({"id": id, "sq_data": False} | sample)

    overlap = set(used_samples) & set(result.iloc[selected_ids].index.tolist())
    print(f"overlap >> {len(overlap)} ({len(used_samples)}, {target_nums})")

    precoreset_data.extend(coreset_data)

    return coreset_data, precoreset_data

def selection_Random(args):
    result = PKLReader.read(args.pkl_path)
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool
    target_nums = int(len(data_pool) * args.ver * args.budget)
    selected_ids = random.sample(result.index.tolist(), target_nums)
    coreset_data = []
    for id, sample in zip(result.loc[selected_ids].index.tolist(), result.loc[selected_ids]["text"].tolist()):
        coreset_data.append({"id": id} | sample)

    return coreset_data, None

def selection_PPL(args):
    result = PKLReader.read(args.pkl_path)
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool
    target_nums = int(len(data_pool) * args.ver * args.budget)
    selected_ids = result["l"].nlargest(target_nums).index.tolist()
    coreset_data = []
    for id, sample in zip(result.loc[selected_ids].index.tolist(), result.loc[selected_ids]["text"].tolist()):
        coreset_data.append({"id": id} | sample)

    return coreset_data, None

def selection_IFD(args):
    result = PKLReader.read(args.pkl_path)
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool
    result = result[result.IFD <= 1]

    target_nums = int(len(data_pool) * args.ver * args.budget)
    selected_ids = result["IFD"].nlargest(target_nums).index.tolist()
    coreset_data = []
    for id, sample in zip(result.loc[selected_ids].index.tolist(), result.loc[selected_ids]["text"].tolist()):
        coreset_data.append({"id": id} | sample)

    return coreset_data, None

def main(args=None):
    # args = parse_args(args=args) 

    if args.method == "D3":
        coreset_data, precoreset_data = selection_D3(args)
    elif args.method == "RANDOM":
        coreset_data, precoreset_data = selection_Random(args)
    elif args.method == "PPL":
        coreset_data, precoreset_data = selection_PPL(args)
    elif args.method == "IFD":
        coreset_data, precoreset_data = selection_IFD(args)

    elif args.method.startswith("D3W"):
        coreset_data, precoreset_data = selection_D3w(args)
    # coreset_path = os.path.join(args.coreset_path, str(args.ver), f"coreset.json")
    coreset_path = args.coreset_path
    print(f"[sel_data.py] >> Coreset data saved to {coreset_path}")
    save_json_data(coreset_data, coreset_path)

    if precoreset_data:
        print(f"[sel_data.py] >> Precoreset data saved to {args.precoreset_path}")
        save_json_data(precoreset_data, args.precoreset_path)

def get_args():
    parser = argparse.ArgumentParser(description="Selection Data")
    parser.add_argument("--pkl_path", type=str, default= r'/lamda12/matc/data4090/datasets/D3/Qwen2_5_7B/ds_4/bkl_all_0.pkl', help="Path to the pkl file")
    parser.add_argument("--teather_pkl_path", type=str, default= r'/lamda12/matc/data4090/datasets/D3/Qwen2_5_7B_5epoch/ds_4/bkl_all_1.pkl', help="Path to the pkl file")
    parser.add_argument("--train_data_path", type=str, default=r'/lamda12/matc/data4090/code/open-thoughts/data/bkl_100.json' , help="Path to the training data")
    parser.add_argument("--coreset_path", type=str, default=r'/lamda12/matc/data4090/code/open-thoughts/data/bkl_d3_base_20.json' , help="Path to save the coreset data")
    parser.add_argument("--precoreset_path", type=str, default=r'/lamda12/matc/data4090/code/open-thoughts/data/bkl_d3_base_20_pre.json' , help="Path to save the precoreset data")
    parser.add_argument("--method", type=str, default="D3", choices=["D3", "RANDOM", "PPL", "IFD", "D3W1"], help="Selection method")
    parser.add_argument("--ver", type=int, default=1, help="Version of the selection")
    parser.add_argument("--budget", type=float, default=0.2, help="Budget for selection")

    return parser.parse_args()
if __name__ == "__main__":
    args = get_args()
    main(args)

    
