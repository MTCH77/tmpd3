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

from ..utils.tools import parse_args, load_json_data, save_json_data
from ..utils.pklreader import PKLReader

device = "cuda" if torch.cuda.is_available() else "cpu"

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

    scores = scores_t * scores_q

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
    args = parse_args(args=args) 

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

    print(f"[sel_data.py] >> Coreset data saved to {args.coreset_path}")
    save_json_data(coreset_data, args.coreset_path)

    if precoreset_data:
        print(f"[sel_data.py] >> Precoreset data saved to {args.precoreset_path}")
        save_json_data(precoreset_data, args.precoreset_path)


    
