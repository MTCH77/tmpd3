import os
import json
import torch
import numpy as np
from tqdm import tqdm
import pandas as pd
from transformers import AutoTokenizer , AutoModelForCausalLM
import pickle
from utils.pklreader import PKLReader

def load_json_data(data_path):
    try:
        with open(data_path, "r") as file:
            data1 = json.load(file)
    except:
        with open(data_path, "r") as file:
            data1 = [json.loads(line) for line in file]
    return data1
pkl_path1 = '/lamda12/matc/code/D3/d3output/qwen2_5_7b_alpaca/ds/result_Qwen2.5-14B-Instruct_1_5.pkl'
# pkl_path2 = '/lamda12/matc/code/D3/d3output/qwen2_5_7b_alpaca/ds/result_Qwen2.5-14B-Instruct_1_5.pkl'
pkl_path = '/data0/matc/d3output/qwen2_5_7b_alpaca/ds/result_Qwen2.5-14B-Instruct_1_5.pkl'
pkl_path1 = r'/lamda12/matc/code/D3/d3output/DeepSeek_14b_deepmath/ds/result_DeepSeek-R1-Distill-Qwen-14B_1_5.pkl' 
pkl_path1 = r'/lamda12/matc/code/D3/d3output/DeepSeek_14b_deepmath/ds/result_DeepSeek-R1-Distill-Qwen-14B_0.pkl' 
pkl_path1 = r'/lamda12/matc/data4090/datasets/D3/Qwen2_5_7B_5epoch/ds_4/bkl_all_1.pkl'
data1 = PKLReader.read(pkl_path1)
# data2 = PKLReader.read(pkl_path2)
print(data1.head(10))

import numpy as np
import matplotlib.pyplot as plt

# 生成示例数据 - 替换为你的实际数据
feature = 'IFD'
def get_image(feature, data1,name):
    data1 = data1[feature].to_numpy()  # 这里用随机数代替你的实际数据

    # 创建直方图
    plt.figure(figsize=(12, 6))
    n, bins, patches = plt.hist(data1, bins=100, color='skyblue', edgecolor='black')

    # # 添加标签和标题
    plt.title('Distribution of Float Values (0-1)', fontsize=14)
    plt.xlabel('Value Range', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.grid(axis='y', alpha=0.5)

    # 显示图表
    plt.show()
    plt.savefig(f'/lamda12/matc/code/D3/eds/package/eds/exps/qwen2_5_7b_alpaca/{name}_{feature}.png')
# get_image('sq_logits',data1, 'bkl_qwen')
get_image('score_q',data1, 'bkl_qwen')
# get_image('lenout',data1, 'bkl_qwen')
# get_image('score_t',data1, 'bkl_qwen')
# get_image('score_s',data1, 'bkl_qwen')

# raw_data = load_json_data('/lamda12/matc/data4090/code/open-thoughts/data/bkl_100.json')
# # top_data = data1.sort_values(by='sf_logits', ascending=False, key=(lambda x : list(x)[4])).head(100)
# # low_data = data1.sort_values(by='sf_logits', ascending=True, key=(lambda x : list(x)[4])).head(100)
# # top_data_id = top_data.index.tolist()
# # low_data_id = low_data.index.tolist()
# # sorted_data = data1.sort_values(by='sf_logits', ascending=False)
# # sorted_data_id = sorted_data.index.tolist()
# # print(data1)
# # print(type(data1))
# # print(len(data1))
# # print(top_data)
# # print(low_data)
# def get_and_print_top(data,raw_data, keys):
#     top_data = data.sort_values(by=keys, ascending=False).head(20)
#     low_data = data.sort_values(by=keys, ascending=True).head(20)
#     top_data_id = top_data.index.tolist()
#     low_data_id = low_data.index.tolist()
#     print(top_data.head(10))
#     print(low_data.head(10))
#     print_top_data(raw_data,top_data_id,low_data_id)
    


# def get_length(raw_data, top_data_id,low_data_id):
#     top_r_length = []
#     top_i_length = []
#     low_r_length = []
#     low_i_length = []
#     r_length = []
#     i_length = []
#     for i in top_data_id:
#         top_r_length.append( len(raw_data[i]['output'].split(' '))   )
#         top_i_length.append(len(raw_data[i]['instruction'].split(' '))   )
#     for i in low_data_id:
#         low_r_length.append( len(raw_data[i]['output'].split(' '))   )   
#         low_i_length.append(len(raw_data[i]['instruction'].split(' '))   )  
        
#     for i in range(len(raw_data)):
#         r_length.append( len(raw_data[i]['output'].split(' '))   )   
#         i_length.append(len(raw_data[i]['instruction'].split(' '))   )  
#     print(np.mean(np.array(top_r_length)), np.std(np.array(top_r_length)), np.max(np.array(top_r_length)), np.min(np.array(top_r_length)))
#     print(np.mean(np.array(low_r_length)), np.std(np.array(low_r_length)), np.max(np.array(low_r_length)), np.min(np.array(low_r_length)))
#     print(np.mean(np.array(r_length)), np.std(np.array(r_length)), np.max(np.array(r_length)), np.min(np.array(r_length)))

     
# def print_top_data(raw_data, top_data_id,low_data_id):
#     print('############## Top 10 data1 ##############')
#     for i in top_data_id:
#         print(raw_data[i] , '\n')
#     print('############## Low 10 data1 ##############')
#     for i in low_data_id:
#         print(raw_data[i] + '\n')



# def sim(id1,id2):
#     return (len(id1) - len(id1-id2))/len(id1)
# def get_sim(data1,data2,feature,ascending,headnum):
#     id1 = data1.sort_values(by=feature, ascending=ascending).head(headnum).index.tolist()
#     id2 = data2.sort_values(by=feature, ascending=ascending).head(headnum).index.tolist()
#     print(data1.sort_values(by=feature, ascending=ascending).head(headnum))
#     print(data2.sort_values(by=feature, ascending=ascending).head(headnum))
#     return sim(set(id1),set(id2))

# def print_sim(data1,data2):
#     print(get_sim(data1,data2,'score_q',True,1000))
#     print(get_sim(data1,data2,'score_q',False,1000))
#     print(get_sim(data1,data2,'score_q',True,100))
#     print(get_sim(data1,data2,'score_q',False,100))
#     print(get_sim(data1,data2,'score_q',True,200))
#     print(get_sim(data1,data2,'score_q',False,200))
#     print(get_sim(data1,data2,'score_q',True,2000))
#     print(get_sim(data1,data2,'score_q',False,2000))
#     print(get_sim(data1,data2,'score_q',True,3000))
#     print(get_sim(data1,data2,'score_q',False,3000))

#     print(get_sim(data1,data2,'score_q',True,4000))
#     print(get_sim(data1,data2,'score_q',False,4000))
#     print(get_sim(data1,data2,'score_q',True,5000))
#     print(get_sim(data1,data2,'score_q',False,5000))

#     print(get_sim(data1,data2,'score_q',True,6000))
#     print(get_sim(data1,data2,'score_q',False,6000))
#     print(get_sim(data1,data2,'score_q',True,7000))
#     print(get_sim(data1,data2,'score_q',False,7000))

# # print_top_data(raw_data=raw_data,top_data_id=top_data_id, low_data_id=low_data_id)
# # get_and_print_top(data1, 'ifd')
# get_and_print_top(data1,raw_data,'IFD')
# get_and_print_top(data1, 'h')
# get_and_print_top(data1, 'score_t')
# get_and_print_top(data1, 'score_s')
