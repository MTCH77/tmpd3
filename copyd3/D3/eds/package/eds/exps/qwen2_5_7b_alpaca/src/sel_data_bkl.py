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

device = "cuda" if torch.cuda.is_available() else "cpu"
# device = "cpu"

def distance(A, B, normlized=True, method="Euclidean"):
    if method == "Euclidean":
        squared_norm_A = (A**2).sum(dim=1, keepdim=True)
        squared_norm_B = (B**2).sum(dim=1, keepdim=True)
        distances = squared_norm_A + squared_norm_B.t() - 2 * A @ B.t()
        A_norm, B_norm, A, B = None,None,None,None
        distances = torch.clamp(distances, min=0.0)
        distances = distances.sqrt()
    elif method == "Cosine":
        A_norm = A / A.norm(dim=1, keepdim=True)
        B_norm = B / B.norm(dim=1, keepdim=True)
        distances = A_norm @ B_norm.t()
        A_norm, B_norm, A, B = None,None,None,None
        # distances = torch.clamp(distances, min=0.0, max=1.0)
        for i in tqdm(range(len(distances))):
            distances[i] = 1 - torch.clamp(distances[i], min=0.0, max=1.0)
            # for j in range(len(distances[i])):
            #     if distances[i][j] > 1:
            #         distances[i][j] = 1
            #     elif distances[i][j] < 0:
            #         distances[i][j] = 0
        # distances = 1 - distances
    
    if normlized:
        t = (distances.max() - distances.min())
        min_d = distances.min() / t
        for i in tqdm(range(len(distances))):
            # tmp = distances[i] / t - min_d
            distances[i] = distances[i] / t - min_d
            # if sum(tmp!=distances[i]) > 0:
                # print('Wrong')
                
    return distances
def get_token_len(args):
    with open(args.len_path,'r',encoding='utf-8') as f:
        token_lens = []
        for l in f.readlines():
            token_lens.append(int(l.strip()))
    select_token_len = int(sum(token_lens) * args.budget)
    return token_lens, select_token_len 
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
    print(result_teacher)
    result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    result_hard = PKLReader.read(args.hard_pkl_path) ## 
    result["hard_score_q"] = result_hard["score"] ## 
    result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    result["scores_len"] = result_filter["score_len"] ## 
    result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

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
    scores_len = result["scores_len"].to_numpy()
    scores_think_num = result["scores_think_num"].to_numpy() 
    scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores =  scores_q * scores_t * scores_hard * scores_len * scores_think_num * scores_think_per_token
    sort_scores = sorted(scores)
    print(f'Top score:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_q)
    print(f'Top scores_q:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_hard)
    print(f'Top scores_hard:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_len)
    print(f'Top scores_len:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_num)
    print(f'Top scores_think_num:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_per_token)
    print(f'Top scores_think_per_token:{sort_scores[-20:]}')
    sort_scores = None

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
def selection_D3_think(args):
    
    token_lens, select_token_len = get_token_len(args)
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.teather_pkl_path)
    print(result_teacher)
    result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    result_hard = PKLReader.read(args.hard_pkl_path) ## 
    result["hard_score_q"] = result_hard["score"] ## 
    result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    result["scores_len"] = result_filter["score_len"] ## 
    result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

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
    scores_len = result["scores_len"].to_numpy()
    scores_think_num = result["scores_think_num"].to_numpy() 
    scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores = scores_think_num * scores_think_per_token
    # sort_scores = sorted(scores)
    # print(f'Top score:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_q)
    # print(f'Top scores_q:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_hard)
    # print(f'Top scores_hard:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_len)
    # print(f'Top scores_len:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_think_num)
    # print(f'Top scores_think_num:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_think_per_token)
    # print(f'Top scores_think_per_token:{sort_scores[-20:]}')
    # sort_scores = None

    target_nums = int(len(data_pool) * args.ver * args.budget) - len(used_samples)
    
    selected_ids = np.argsort(scores)[-2*target_nums:][::-1]
    coreset_data = []
    tmp_token_sum = 0
    for idx, sample in zip(result.iloc[selected_ids].index.tolist(), result.iloc[selected_ids]["text"].tolist()):
        coreset_data.append({"id": idx, "sq_data": False} | sample)
        tmp_token_sum += token_lens[idx]
        if tmp_token_sum > select_token_len:
            break

    print(f">> Greedy selection [{args.budget}: {len(coreset_data)}] ..")
    overlap = set(used_samples) & set(result.iloc[selected_ids].index.tolist())
    print(f"overlap >> {len(overlap)} ({len(used_samples)}, {target_nums})")

    precoreset_data.extend(coreset_data)

    return coreset_data, precoreset_data
def selection_D3_len(args):
    
    token_lens, select_token_len = get_token_len(args)
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.teather_pkl_path)
    print(result_teacher)
    result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    result_hard = PKLReader.read(args.hard_pkl_path) ## 
    result["hard_score_q"] = result_hard["score"] ## 
    result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    result["scores_len"] = result_filter["score_len"] ## 
    result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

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
    scores_len = result["scores_len"].to_numpy()
    scores_think_num = result["scores_think_num"].to_numpy() 
    scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores =  scores_len 
    sort_scores = sorted(scores)
    print(f'Top score:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_q)
    # print(f'Top scores_q:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_hard)
    # print(f'Top scores_hard:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_len)
    print(f'Top scores_len:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_think_num)
    # print(f'Top scores_think_num:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_think_per_token)
    # print(f'Top scores_think_per_token:{sort_scores[-20:]}')
    # sort_scores = None

    target_nums = int(len(data_pool) * args.ver * args.budget) - len(used_samples)
    # print(f">> Greedy selection [{args.budget}: {target_nums}] ..")
    
    selected_ids = np.argsort(scores)[-2*target_nums:][::-1]
    coreset_data = []
    tmp_token_sum = 0
    for idx, sample in zip(result.iloc[selected_ids].index.tolist(), result.iloc[selected_ids]["text"].tolist()):
        coreset_data.append({"id": idx, "sq_data": False} | sample)
        tmp_token_sum += token_lens[idx]
        if tmp_token_sum > select_token_len:
            break
    print(f">> Greedy selection [{args.budget}: {len(coreset_data)}] ..")
    overlap = set(used_samples) & set(result.iloc[selected_ids].index.tolist())
    print(f"overlap >> {len(overlap)} ({len(used_samples)}, {target_nums})")

    precoreset_data.extend(coreset_data)

    return coreset_data, precoreset_data
def selection_D3_teacher(args):
    
    token_lens, select_token_len = get_token_len(args)
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.teather_pkl_path)
    print(result_teacher)
    result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    result_hard = PKLReader.read(args.hard_pkl_path) ## 
    result["hard_score_q"] = result_hard["score"] ## 
    result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    result["scores_len"] = result_filter["score_len"] ## 
    result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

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
    scores_len = result["scores_len"].to_numpy()
    scores_think_num = result["scores_think_num"].to_numpy() 
    scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores =  scores_q 
    sort_scores = sorted(scores)
    print(f'Top score:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_q)
    print(f'Top scores_q:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_hard)
    # print(f'Top scores_hard:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_len)
    # print(f'Top scores_len:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_think_num)
    # print(f'Top scores_think_num:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_think_per_token)
    # print(f'Top scores_think_per_token:{sort_scores[-20:]}')
    # sort_scores = None

    target_nums = int(len(data_pool) * args.ver * args.budget) - len(used_samples)
    # print(f">> Greedy selection [{args.budget}: {target_nums}] ..")
    
    # used_ids = result.index.get_indexer(used_samples).tolist()
    # selected_ids = weighted_greedy_coreset_selection(scores, positions, target_nums=target_nums, used_ids=used_ids)

    selected_ids = np.argsort(scores)[-2*target_nums:][::-1]
    coreset_data = []
    tmp_token_sum = 0
    for idx, sample in zip(result.iloc[selected_ids].index.tolist(), result.iloc[selected_ids]["text"].tolist()):
        coreset_data.append({"id": idx, "sq_data": False} | sample)
        tmp_token_sum += token_lens[idx]
        if tmp_token_sum > select_token_len:
            break
    print(f">> Greedy selection [{args.budget}: {len(coreset_data)}] ..")
    overlap = set(used_samples) & set(result.iloc[selected_ids].index.tolist())
    print(f"overlap >> {len(overlap)} ({len(used_samples)}, {target_nums})")

    precoreset_data.extend(coreset_data)

    return coreset_data, precoreset_data
def selection_D3_hard(args):
    token_lens, select_token_len = get_token_len(args)
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.teather_pkl_path)
    print(result_teacher)
    result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    result_hard = PKLReader.read(args.hard_pkl_path) ## 
    result["hard_score_q"] = result_hard["score"] ## 
    result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    result["scores_len"] = result_filter["score_len"] ## 
    result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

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
    scores_len = result["scores_len"].to_numpy()
    scores_think_num = result["scores_think_num"].to_numpy() 
    scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores =  scores_hard
    sort_scores = sorted(scores)
    print(f'Top score:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_q)
    # print(f'Top scores_q:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_hard)
    print(f'Top scores_hard:{sort_scores[-20:]}')
    sort_scores = None
    # sort_scores = sorted(scores_len)
    # print(f'Top scores_len:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_think_num)
    # print(f'Top scores_think_num:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_think_per_token)
    # print(f'Top scores_think_per_token:{sort_scores[-20:]}')
    # sort_scores = None

    target_nums = int(len(data_pool) * args.ver * args.budget) - len(used_samples)
    # print(f">> Greedy selection [{args.budget}: {target_nums}] ..")
    
    # used_ids = result.index.get_indexer(used_samples).tolist()
    # selected_ids = weighted_greedy_coreset_selection(scores, positions, target_nums=target_nums, used_ids=used_ids)
    
    selected_ids = np.argsort(scores)[-2*target_nums:][::-1]
    coreset_data = []
    tmp_token_sum = 0
    for idx, sample in zip(result.iloc[selected_ids].index.tolist(), result.iloc[selected_ids]["text"].tolist()):
        coreset_data.append({"id": idx, "sq_data": False} | sample)
        tmp_token_sum += token_lens[idx]
        if tmp_token_sum > select_token_len:
            break
    print(f">> Greedy selection [{args.budget}: {len(coreset_data)}] ..")
    overlap = set(used_samples) & set(result.iloc[selected_ids].index.tolist())
    print(f"overlap >> {len(overlap)} ({len(used_samples)}, {target_nums})")

    precoreset_data.extend(coreset_data)

    return coreset_data, precoreset_data
def selection_D3_difficult(args):
    token_lens, select_token_len = get_token_len(args)
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.teather_pkl_path)
    print(result_teacher)
    result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    result_hard = PKLReader.read(args.hard_pkl_path) ## 
    result["hard_score_q"] = result_hard["score"] ## 
    result_hard = None

    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    result["scores_len"] = result_filter["score_len"] ## 
    result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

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
    scores_len = result["scores_len"].to_numpy()
    scores_think_num = result["scores_think_num"].to_numpy() 
    scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores =  scores_t
    sort_scores = sorted(scores)
    print(f'Top score:{sort_scores[-20:]}')
    sort_scores = None

    target_nums = int(len(data_pool) * args.ver * args.budget) - len(used_samples)
    # print(f">> Greedy selection [{args.budget}: {target_nums}] ..")
    
    # used_ids = result.index.get_indexer(used_samples).tolist()
    # selected_ids = weighted_greedy_coreset_selection(scores, positions, target_nums=target_nums, used_ids=used_ids)
    token_lens, select_token_len = get_token_len(args)
    selected_ids = np.argsort(scores)[-2*target_nums:][::-1]
    
    coreset_data = []
    tmp_token_sum = 0
    for idx, sample in zip(result.iloc[selected_ids].index.tolist(), result.iloc[selected_ids]["text"].tolist()):
        coreset_data.append({"id": idx, "sq_data": False} | sample)
        tmp_token_sum += token_lens[idx]
        if tmp_token_sum > select_token_len:
            break
    print(f">> Greedy selection [{args.budget}: {len(coreset_data)}] ..")
    overlap = set(used_samples) & set(result.iloc[selected_ids].index.tolist())
    print(f"overlap >> {len(overlap)} ({len(used_samples)}, {target_nums})")

    precoreset_data.extend(coreset_data)

    return coreset_data, precoreset_data
def selection_D3_diversity(args):
    token_lens, select_token_len = get_token_len(args)
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.teather_pkl_path)
    print(result_teacher)
    result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    result_hard = PKLReader.read(args.hard_pkl_path) ## 
    result["hard_score_q"] = result_hard["score"] ## 
    result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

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


    # scores =  scores_q * scores_t * scores_hard * scores_len * scores_think_num * scores_think_per_token
    scores = np.ones_like(scores_t)
    target_nums = int(len(data_pool) * args.ver * args.budget) - len(used_samples)
    # print(f">> Greedy selection [{args.budget}: {target_nums}] ..")
    
    used_ids = result.index.get_indexer(used_samples).tolist()
    selected_ids = weighted_greedy_coreset_selection(scores, positions, target_nums=2*target_nums, used_ids=used_ids)

    token_lens, select_token_len = get_token_len(args)
    coreset_data = []
    tmp_token_sum = 0
    for idx, sample in zip(result.iloc[selected_ids].index.tolist(), result.iloc[selected_ids]["text"].tolist()):
        coreset_data.append({"id": idx, "sq_data": False} | sample)
        tmp_token_sum += token_lens[idx]
        if tmp_token_sum > select_token_len:
            break
    print(f">> Greedy selection [{args.budget}: {len(coreset_data)}] ..")
    overlap = set(used_samples) & set(result.iloc[selected_ids].index.tolist())
    print(f"overlap >> {len(overlap)} ({len(used_samples)}, {target_nums})")

    precoreset_data.extend(coreset_data)

    return coreset_data, precoreset_data

def selection_D3_no_think(args):
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.teather_pkl_path)
    print(result_teacher)
    result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    result_hard = PKLReader.read(args.hard_pkl_path) ## 
    result["hard_score_q"] = result_hard["score"] ## 
    result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    result["scores_len"] = result_filter["score_len"] ## 
    # result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    # result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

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
    scores_len = result["scores_len"].to_numpy()
    # scores_think_num = result["scores_think_num"].to_numpy() 
    # scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores =  scores_q * scores_t * scores_hard * scores_len#* scores_len * scores_think_num * scores_think_per_token
    sort_scores = sorted(scores)
    print(f'Top score:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_q)
    print(f'Top scores_q:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_hard)
    print(f'Top scores_hard:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_len)
    print(f'Top scores_len:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_think_num)
    # print(f'Top scores_think_num:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_think_per_token)
    # print(f'Top scores_think_per_token:{sort_scores[-20:]}')
    # sort_scores = None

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
def selection_D3_no_len(args):
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.teather_pkl_path)
    print(result_teacher)
    result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    result_hard = PKLReader.read(args.hard_pkl_path) ## 
    result["hard_score_q"] = result_hard["score"] ## 
    result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    # result["scores_len"] = result_filter["score_len"] ## 
    result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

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
    # scores_len = result["scores_len"].to_numpy()
    scores_think_num = result["scores_think_num"].to_numpy() 
    scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores =  scores_q * scores_t * scores_hard * scores_think_num * scores_think_per_token
    sort_scores = sorted(scores)
    print(f'Top score:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_q)
    print(f'Top scores_q:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_hard)
    print(f'Top scores_hard:{sort_scores[-20:]}')
    sort_scores = None
    # sort_scores = sorted(scores_len)
    # print(f'Top scores_len:{sort_scores[-20:]}')
    # sort_scores = None
    sort_scores = sorted(scores_think_num)
    print(f'Top scores_think_num:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_per_token)
    print(f'Top scores_think_per_token:{sort_scores[-20:]}')
    sort_scores = None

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
def selection_D3_no_teather(args):
    result = PKLReader.read(args.pkl_path)
    # result_teacher = PKLReader.read(args.teather_pkl_path)
    # print(result_teacher)
    # result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    result_hard = PKLReader.read(args.hard_pkl_path) ## 
    result["hard_score_q"] = result_hard["score"] ## 
    result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    result["scores_len"] = result_filter["score_len"] ## 
    result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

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
    # scores_q = result["teacher_score_q"].to_numpy()
    scores_hard = result["hard_score_q"].to_numpy()
    scores_len = result["scores_len"].to_numpy()
    scores_think_num = result["scores_think_num"].to_numpy() 
    scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores =  scores_t * scores_len * scores_hard * scores_think_num * scores_think_per_token
    sort_scores = sorted(scores)
    print(f'Top score:{sort_scores[-20:]}')
    sort_scores = None
    # sort_scores = sorted(scores_q)
    # print(f'Top scores_q:{sort_scores[-20:]}')
    # sort_scores = None
    sort_scores = sorted(scores_hard)
    print(f'Top scores_hard:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_len)
    print(f'Top scores_len:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_num)
    print(f'Top scores_think_num:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_per_token)
    print(f'Top scores_think_per_token:{sort_scores[-20:]}')
    sort_scores = None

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
def selection_D3_no_hard(args):
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.teather_pkl_path)
    print(result_teacher)
    result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    # result_hard = PKLReader.read(args.hard_pkl_path) ## 
    # result["hard_score_q"] = result_hard["score"] ## 
    # result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    result["scores_len"] = result_filter["score_len"] ## 
    result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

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
    # scores_hard = result["hard_score_q"].to_numpy()
    scores_len = result["scores_len"].to_numpy()
    scores_think_num = result["scores_think_num"].to_numpy() 
    scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores =  scores_t * scores_len * scores_q * scores_think_num * scores_think_per_token
    sort_scores = sorted(scores)
    print(f'Top score:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_q)
    print(f'Top scores_q:{sort_scores[-20:]}')
    sort_scores = None
    # sort_scores = sorted(scores_hard)
    # print(f'Top scores_hard:{sort_scores[-20:]}')
    # sort_scores = None
    sort_scores = sorted(scores_len)
    print(f'Top scores_len:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_num)
    print(f'Top scores_think_num:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_per_token)
    print(f'Top scores_think_per_token:{sort_scores[-20:]}')
    sort_scores = None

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
def selection_D3_no_difficult(args):
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.teather_pkl_path)
    print(result_teacher)
    result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    result_hard = PKLReader.read(args.hard_pkl_path) ## 
    result["hard_score_q"] = result_hard["score"] ## 
    result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    result["scores_len"] = result_filter["score_len"] ## 
    result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

    used_samples, precoreset_data = [], []
    for v in range(1, args.ver):
        v_coreset_path = args.coreset_path.replace(fr"/{args.ver}/", fr"/{v}/")
        coreset_v = load_json_data(v_coreset_path)
        for sample in coreset_v:
            if not sample["sq_data"]:
                precoreset_data.append(sample)
                used_samples.append(sample["id"])
    
    # scores_t = result["score_t"].to_numpy()
    positions  = result["embedding"].to_numpy()
    scores_q = result["teacher_score_q"].to_numpy()
    scores_hard = result["hard_score_q"].to_numpy()
    scores_len = result["scores_len"].to_numpy()
    scores_think_num = result["scores_think_num"].to_numpy() 
    scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores =  scores_hard * scores_len * scores_q * scores_think_num * scores_think_per_token
    sort_scores = sorted(scores)
    print(f'Top score:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_q)
    print(f'Top scores_q:{sort_scores[-20:]}')
    sort_scores = None
    # sort_scores = sorted(scores_hard)
    # print(f'Top scores_hard:{sort_scores[-20:]}')
    # sort_scores = None
    sort_scores = sorted(scores_len)
    print(f'Top scores_len:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_num)
    print(f'Top scores_think_num:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_per_token)
    print(f'Top scores_think_per_token:{sort_scores[-20:]}')
    sort_scores = None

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

def selection_D3_no_diversity(args):
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.teather_pkl_path)
    print(result_teacher)
    result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    # result_hard = PKLReader.read(args.hard_pkl_path) ## 
    # result["hard_score_q"] = result_hard["score"] ## 
    # result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    result["scores_len"] = result_filter["score_len"] ## 
    result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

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
    # scores_hard = result["hard_score_q"].to_numpy()
    scores_len = result["scores_len"].to_numpy()
    scores_think_num = result["scores_think_num"].to_numpy() 
    scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores =  scores_q * scores_t * scores_len * scores_think_num * scores_think_per_token
    sort_scores = sorted(scores)
    print(f'Top score:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_q)
    print(f'Top scores_q:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_hard)
    # print(f'Top scores_hard:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_len)
    print(f'Top scores_len:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_num)
    print(f'Top scores_think_num:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_per_token)
    print(f'Top scores_think_per_token:{sort_scores[-20:]}')
    sort_scores = None

    target_nums = int(len(data_pool) * args.ver * args.budget) - len(used_samples)
    print(f">> Greedy selection [{args.budget}: {target_nums}] ..")
    
    # used_ids = result.index.get_indexer(used_samples).tolist()
    # selected_ids = weighted_greedy_coreset_selection(scores, positions, target_nums=target_nums, used_ids=used_ids)
    
    selected_ids = np.argsort(scores)[-target_nums:][::-1]
    coreset_data = []
    for id, sample in zip(result.iloc[selected_ids].index.tolist(), result.iloc[selected_ids]["text"].tolist()):
        coreset_data.append({"id": id, "sq_data": False} | sample)

    overlap = set(used_samples) & set(result.iloc[selected_ids].index.tolist())
    print(f"overlap >> {len(overlap)} ({len(used_samples)}, {target_nums})")

    precoreset_data.extend(coreset_data)

    return coreset_data, precoreset_data

def selection_D3_no_think_new(args):
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.teather_pkl_path)
    print(result_teacher)
    result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    # result_hard = PKLReader.read(args.hard_pkl_path) ## 
    # result["hard_score_q"] = result_hard["score"] ## 
    # result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    result["scores_len"] = result_filter["score_len"] ## 
    # result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    # result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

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
    # scores_hard = result["hard_score_q"].to_numpy()
    scores_len = result["scores_len"].to_numpy()
    # scores_think_num = result["scores_think_num"].to_numpy() 
    # scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores =  scores_q * scores_t  * scores_len# * scores_think_num * scores_think_per_token
    sort_scores = sorted(scores)
    print(f'Top score:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_q)
    print(f'Top scores_q:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_hard)
    # print(f'Top scores_hard:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_len)
    print(f'Top scores_len:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_think_num)
    # print(f'Top scores_think_num:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_think_per_token)
    # print(f'Top scores_think_per_token:{sort_scores[-20:]}')
    # sort_scores = None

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
def selection_D3_no_len_new(args):
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.teather_pkl_path)
    print(result_teacher)
    result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    # result_hard = PKLReader.read(args.hard_pkl_path) ## 
    # result["hard_score_q"] = result_hard["score"] ## 
    # result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    # result["scores_len"] = result_filter["score_len"] ## 
    result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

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
    # scores_hard = result["hard_score_q"].to_numpy()
    # scores_len = result["scores_len"].to_numpy()
    scores_think_num = result["scores_think_num"].to_numpy() 
    scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores =  scores_q * scores_t * scores_think_num * scores_think_per_token
    sort_scores = sorted(scores)
    print(f'Top score:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_q)
    print(f'Top scores_q:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_hard)
    # print(f'Top scores_hard:{sort_scores[-20:]}')
    sort_scores = None
    # sort_scores = sorted(scores_len)
    # print(f'Top scores_len:{sort_scores[-20:]}')
    # sort_scores = None
    sort_scores = sorted(scores_think_num)
    print(f'Top scores_think_num:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_per_token)
    print(f'Top scores_think_per_token:{sort_scores[-20:]}')
    sort_scores = None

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
def selection_D3_no_teather_new(args):
    result = PKLReader.read(args.pkl_path)
    # result_teacher = PKLReader.read(args.teather_pkl_path)
    # print(result_teacher)
    # result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    result_hard = PKLReader.read(args.hard_pkl_path) ## 
    result["hard_score_q"] = result_hard["score"] ## 
    result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    result["scores_len"] = result_filter["score_len"] ## 
    result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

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
    # scores_q = result["teacher_score_q"].to_numpy()
    scores_hard = result["hard_score_q"].to_numpy()
    scores_len = result["scores_len"].to_numpy()
    scores_think_num = result["scores_think_num"].to_numpy() 
    scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores =  scores_t * scores_len * scores_hard * scores_think_num * scores_think_per_token
    sort_scores = sorted(scores)
    print(f'Top score:{sort_scores[-20:]}')
    sort_scores = None
    # sort_scores = sorted(scores_q)
    # print(f'Top scores_q:{sort_scores[-20:]}')
    # sort_scores = None
    sort_scores = sorted(scores_hard)
    print(f'Top scores_hard:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_len)
    print(f'Top scores_len:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_num)
    print(f'Top scores_think_num:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_per_token)
    print(f'Top scores_think_per_token:{sort_scores[-20:]}')
    sort_scores = None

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
def selection_D3_no_difficult_new(args):
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.teather_pkl_path)
    print(result_teacher)
    result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    # result_hard = PKLReader.read(args.hard_pkl_path) ## 
    # result["hard_score_q"] = result_hard["score"] ## 
    # result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    result["scores_len"] = result_filter["score_len"] ## 
    result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

    used_samples, precoreset_data = [], []
    for v in range(1, args.ver):
        v_coreset_path = args.coreset_path.replace(fr"/{args.ver}/", fr"/{v}/")
        coreset_v = load_json_data(v_coreset_path)
        for sample in coreset_v:
            if not sample["sq_data"]:
                precoreset_data.append(sample)
                used_samples.append(sample["id"])
    
    # scores_t = result["score_t"].to_numpy()
    positions  = result["embedding"].to_numpy()
    scores_q = result["teacher_score_q"].to_numpy()
    # scores_hard = result["hard_score_q"].to_numpy()
    scores_len = result["scores_len"].to_numpy()
    scores_think_num = result["scores_think_num"].to_numpy() 
    scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores =  scores_len * scores_q * scores_think_num * scores_think_per_token
    sort_scores = sorted(scores)
    print(f'Top score:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_q)
    print(f'Top scores_q:{sort_scores[-20:]}')
    sort_scores = None
    # sort_scores = sorted(scores_hard)
    # print(f'Top scores_hard:{sort_scores[-20:]}')
    # sort_scores = None
    sort_scores = sorted(scores_len)
    print(f'Top scores_len:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_num)
    print(f'Top scores_think_num:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_per_token)
    print(f'Top scores_think_per_token:{sort_scores[-20:]}')
    sort_scores = None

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
def selection_D3_no_diversity_new(args):
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.teather_pkl_path)
    print(result_teacher)
    result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    # result_hard = PKLReader.read(args.hard_pkl_path) ## 
    result["hard_score_q"] = result_hard["score"] ## 
    result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    result["scores_len"] = result_filter["score_len"] ## 
    result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool

    result.fillna({'l': 0}, inplace=True)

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
    # scores_hard = result["hard_score_q"].to_numpy()
    scores_len = result["scores_len"].to_numpy()
    scores_think_num = result["scores_think_num"].to_numpy() 
    scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores =  scores_q * scores_t * scores_len * scores_think_num * scores_think_per_token
    sort_scores = sorted(scores)
    print(f'Top score:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_q)
    print(f'Top scores_q:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_hard)
    # print(f'Top scores_hard:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_len)
    print(f'Top scores_len:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_num)
    print(f'Top scores_think_num:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_per_token)
    print(f'Top scores_think_per_token:{sort_scores[-20:]}')
    sort_scores = None

    target_nums = int(len(data_pool) * args.ver * args.budget) - len(used_samples)
    print(f">> Greedy selection [{args.budget}: {target_nums}] ..")
    
    # used_ids = result.index.get_indexer(used_samples).tolist()
    # selected_ids = weighted_greedy_coreset_selection(scores, positions, target_nums=target_nums, used_ids=used_ids)
    
    selected_ids = np.argsort(scores)[-target_nums:][::-1]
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

    result.fillna({'l': 0}, inplace=True)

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
def selection_new_D3(args):
    result = PKLReader.read(args.pkl_path)
    result_teacher = PKLReader.read(args.teather_pkl_path)
    print(result_teacher)
    result["teacher_score_q"] = result_teacher["score"] ## 
    result_teacher = None
    result_hard = PKLReader.read(args.hard_pkl_path) ## 
    result["hard_score_q"] = result_hard["score"] ## 
    result_hard = None
    
    result_filter = PKLReader.read(args.filter_pkl_path) ## 
    result["scores_len"] = result_filter["score_len"] ## 
    result["scores_think_num"] = result_filter["score_think_word_num"] ## 
    result["scores_think_per_token"] = result_filter["score_think_word_num_per_token"] ## 
    result_filter = None
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool


    result.fillna({'l': 0}, inplace=True)
    used_samples, precoreset_data = [], []
    for v in range(1, args.ver):
        v_coreset_path = args.coreset_path.replace(fr"/{args.ver}/", fr"/{v}/")
        coreset_v = load_json_data(v_coreset_path)
        for sample in coreset_v:
            if not sample["sq_data"]:
                precoreset_data.append(sample)
                used_samples.append(sample["id"])
    
    scores_t = result["l"].to_numpy()
    positions  = result["embedding"].to_numpy()
    scores_q = result["teacher_score_q"].to_numpy()
    # scores_hard = result["hard_score_q"].to_numpy()
    scores_len = result["scores_len"].to_numpy()
    scores_think_num = result["scores_think_num"].to_numpy() 
    scores_think_per_token = result["scores_think_per_token"].to_numpy()

    scores =  scores_q * scores_t *  scores_think_num * scores_think_per_token * scores_len
    sort_scores = sorted(scores)
    print(f'Top score:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_q)
    print(f'Top scores_q:{sort_scores[-20:]}')
    sort_scores = None
    # sort_scores = sorted(scores_hard)
    # print(f'Top scores_hard:{sort_scores[-20:]}')
    # sort_scores = None
    # sort_scores = sorted(scores_len)
    # print(f'Top scores_len:{sort_scores[-20:]}')
    # sort_scores = None
    sort_scores = sorted(scores_think_num)
    print(f'Top scores_think_num:{sort_scores[-20:]}')
    sort_scores = None
    sort_scores = sorted(scores_think_per_token)
    print(f'Top scores_think_per_token:{sort_scores[-20:]}')
    sort_scores = None

    target_nums = int(len(data_pool) * args.ver * args.budget) - len(used_samples)
    print(f">> Greedy selection [{args.budget}: {target_nums}] ..")
    
    token_lens, select_token_len = get_token_len(args)
    used_ids = result.index.get_indexer(used_samples).tolist()
    selected_ids = weighted_greedy_coreset_selection(scores, positions, target_nums=2*target_nums, used_ids=used_ids)

    token_lens, select_token_len = get_token_len(args)
    coreset_data = []
    tmp_token_sum = 0
    for idx, sample in zip(result.iloc[selected_ids].index.tolist(), result.iloc[selected_ids]["text"].tolist()):
        coreset_data.append({"id": idx, "sq_data": False} | sample)
        tmp_token_sum += token_lens[idx]
        if tmp_token_sum > select_token_len:
            break
    print(f">> Greedy selection [{args.budget}: {len(coreset_data)}] ..")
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
def selection_Length(args):
    result = PKLReader.read(args.pkl_path)
    data_pool = load_json_data(args.train_data_path)
    result["text"] = data_pool
    target_nums = int(len(data_pool) * args.ver * args.budget)
    selected_ids = result["Length"].nlargest(target_nums).index.tolist()
    coreset_data = []
    for id, sample in zip(result.loc[selected_ids].index.tolist(), result.loc[selected_ids]["text"].tolist()):
        coreset_data.append({"id": id} | sample)

    return coreset_data, None
def main(args=None):
    # args = parse_args(args=args) 

    if args.method == "D3":
        coreset_data, precoreset_data = selection_D3(args)
    elif args.method == "no_len":
        coreset_data, precoreset_data = selection_D3_no_len(args)
    elif args.method == "no_think":
        coreset_data, precoreset_data = selection_D3_no_think(args)
    elif args.method == "no_teather":
        coreset_data, precoreset_data = selection_D3_no_teather(args)
    elif args.method == "no_hard":
        coreset_data, precoreset_data = selection_D3_no_hard(args)
    elif args.method == "no_difficult":
        coreset_data, precoreset_data = selection_D3_no_difficult(args)
    elif args.method == "no_diversity":
        coreset_data, precoreset_data = selection_D3_no_diversity(args)
        
    ## new 
    elif args.method == "no_len_new":
        coreset_data, precoreset_data = selection_D3_no_len_new(args)
    elif args.method == "no_think_new":
        coreset_data, precoreset_data = selection_D3_no_think_new(args)
    elif args.method == "no_teather_new":
        coreset_data, precoreset_data = selection_D3_no_teather_new(args)
    elif args.method == "no_difficult_new":
        coreset_data, precoreset_data = selection_D3_no_difficult_new(args)
    elif args.method == "no_diversity_new":
        coreset_data, precoreset_data = selection_D3_no_diversity_new(args)
           
    elif args.method == "len":
        coreset_data, precoreset_data = selection_D3_len(args)
    elif args.method == "think":
        coreset_data, precoreset_data = selection_D3_think(args)
    elif args.method == "teacher":
        coreset_data, precoreset_data = selection_D3_teacher(args)
    elif args.method == "hard":
        coreset_data, precoreset_data = selection_D3_hard(args)
    elif args.method == "difficult":
        coreset_data, precoreset_data = selection_D3_difficult(args)
    elif args.method == "diversity":
        coreset_data, precoreset_data = selection_D3_diversity(args)
    elif args.method == "new_D3":
        coreset_data, precoreset_data = selection_new_D3(args)
    elif args.method == "RANDOM":
        coreset_data, precoreset_data = selection_Random(args)
    elif args.method == "PPL":
        coreset_data, precoreset_data = selection_PPL(args)
    elif args.method == "IFD":
        coreset_data, precoreset_data = selection_IFD(args)
    elif args.method == 'Length':
        coreset_data, precoreset_data = selection_Length(args)
    elif args.method.startswith("D3W"):
        coreset_data, precoreset_data = selection_D3w(args)
    
    # coreset_path = os.path.join(args.coreset_path, str(args.ver), f"coreset.json")
    coreset_path = args.coreset_path
    print(f"[sel_data.py] >> Coreset data saved to {coreset_path}")
    save_json_data(coreset_data, coreset_path)

    if precoreset_data:
        print(f"[sel_data.py] >> Precoreset data saved to {args.precoreset_path}")
        save_json_data(precoreset_data, args.precoreset_path)

def get_args(datasets_name):
    parser = argparse.ArgumentParser(description="Selection Data")
    method = 'new_D3'
    
    if datasets_name == 'bkl':
        budget = 0.2
        parser.add_argument("--pkl_path", type=str, default= r'/lamda12/matc/data4090/datasets/D3/Qwen2_5_7B/ds_4/bkl_all_base_warm_0.pkl', help="Path to the pkl file")
        parser.add_argument("--len_path", type=str, default= r'/lamda12/matc/mycode/bkl_data_len.txt', help="Path to the pkl file")
        parser.add_argument("--teather_pkl_path", type=str, default= r'/lamda12/matc/data4090/code/open-thoughts/data/bkl_100_teacher.pkl', help="Path to the pkl file")
        parser.add_argument("--hard_pkl_path", type=str, default= r'/lamda12/matc/data4090/code/open-thoughts/data/bkl_100_difficulty.pkl', help="Path to the pkl file")
        parser.add_argument("--filter_pkl_path", type=str, default= r'/lamda12/matc/data4090/datasets/D3/Qwen2_5_7B/ds_4/bkl_100_filter_test.pkl', help="Path to the pkl file")
        parser.add_argument("--train_data_path", type=str, default=r'/lamda12/matc/data4090/code/open-thoughts/data/bkl_100.json' , help="Path to the training data")
        parser.add_argument("--coreset_path", type=str, default=rf'/lamda12/matc/data4090/code/open-thoughts/data/bkl_d3_base_{int(budget*100)}_{method}_true.json' , help="Path to save the coreset data")
        parser.add_argument("--precoreset_path", type=str, default=rf'/lamda12/matc/data4090/code/open-thoughts/data/bkl_d3_base_{int(budget*100)}_{method}_true_pre.json' , help="Path to save the precoreset data")
    else:
        budget = 0.1
        parser.add_argument("--pkl_path", type=str, default= r'/lamda12/matc/data4090/datasets/D3/Qwen2_5_7B/ds_4/openthoughts_all_0_warm_base.pkl', help="Path to the pkl file")
        parser.add_argument("--len_path", type=str, default= r'/lamda12/matc/mycode/openthoughts_data_len.txt', help="Path to the pkl file")
        parser.add_argument("--teather_pkl_path", type=str, default= r'/lamda12/matc/data4090/datasets/D3/Qwen2_5_7B/ds_4/openthoughts_all_2.pkl', help="Path to the pkl file")
        parser.add_argument("--hard_pkl_path", type=str, default= r'/lamda12/matc/data4090/datasets/D3/Qwen2_5_7B/ds_4/open_thoughts_100_difficulty.pkl', help="Path to the pkl file")
        parser.add_argument("--filter_pkl_path", type=str, default= r'/lamda12/matc/data4090/datasets/D3/Qwen2_5_7B/ds_4/open_thoughts_100_filter_test.pkl', help="Path to the pkl file")
        parser.add_argument("--train_data_path", type=str, default=r'/lamda12/matc/data4090/code/open-thoughts/data/open_thoughts_100.json' , help="Path to the training data")
        parser.add_argument("--coreset_path", type=str, default=rf'/lamda12/matc/data4090/code/open-thoughts/data/open_thoughts_d3_base_{int(budget*100)}_{method}_true.json' , help="Path to save the coreset data")
        parser.add_argument("--precoreset_path", type=str, default=rf'/lamda12/matc/data4090/code/open-thoughts/data/open_thoughts_d3_base_{int(budget*100)}_{method}_true_pre.json' , help="Path to save the precoreset data")
    parser.add_argument("--method", type=str, default=rf"{method}", help="Selection method")
    parser.add_argument("--ver", type=int, default=1, help="Version of the selection")
    parser.add_argument("--budget", type=float, default=budget, help="Budget for selection")

    return parser.parse_args()
if __name__ == "__main__":
    datasets_name ='bkl'
    args = get_args(datasets_name)
    main(args)

    
