import os
import json

from utils.pklreader import PKLReader

file_path = '/lamda12/matc/code/D3/d3output/qwen2_5_7b_alpaca/ds/result_Qwen2.5-14B-Instruct_1_5.pkl'

data = PKLReader.read(file_path)
data = data.to_dict()
print(len(data))
print(type(data))
# print(data[100])
print(data.keys())
print(len(data['sf_logits']))
print(data['sf_logits'][0])