import json
from transformers import AutoModelForCausalLM ,AutoTokenizer
from tqdm import tqdm
import pandas as pd
from utils.tools import parse_args, load_json_data
from utils.pklreader import PKLReader
from src.llmtuner.data import Role
from time import time

from code.D3.eds.package.eds.exps.qwen2_5_7b_alpaca.metric.metrics1 import get_forward_result
model_path = '/data1/matc/models/Qwen3-8B'
model = AutoModelForCausalLM.from_pretrained(model_path).cuda()
tokenizer = AutoTokenizer.from_pretrained('/data1/matc/models/Qwen3-8B-Instruct')
file_path  = '/data0/matc/d3output/qwen2_5_7b_alpaca/ds/data.json'
def load_json_data(data_path):
    try:
        with open(data_path, "r") as file:
            data = json.load(file)
    except:
        with open(data_path, "r") as file:
            data = [json.loads(line) for line in file]
    return data
data = load_json_data(file_path)
results = []
samples = []
for sample in tqdm(data):
    samples.append(sample)
    if sample["id"] % 50 == 49: 
        instruction = [i["instruction"] + (f"\n{i['input']}" if i["input"] else "") for i in sample]
        response = [i["output"] for i in sample]
        result = {}
        messages = [{"role": Role.USER, "content": instruction},
                    {"role": Role.ASSISTANT, "content": response}]
        text = tokenizer.apply_chat_template(messages, tokenize=False)
        
        model_inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to(model.device)
        prompt_text = text[:text.rfind(response)]
        response_start_pos = len(tokenizer.encode(prompt_text, truncation=True, max_length=max_length))
        input_ids = model_inputs["input_ids"]
        labels = input_ids.clone()
        labels[0, :response_start_pos] = -100
        a_start = time()
        outputs = model(input_ids, labels=labels, output_hidden_states=True)
        a_end = time()
        print(f"Model inference time: {a_end - a_start:.4f} seconds")
        embedding = outputs.hidden_states[-1].mean(dim=1).squeeze()
        lenout = (labels[0] != -100).sum()
        # result = get_forward_result(samples, tokenizer, model, 
        #     max_length=2048, only_sq=1, method='D3')
        # # result["id"] = sample["id"]
        # results+=result
        # # if result["id"] % 100 == 0: 
        # print(result)
        # samples = []
    else:
        continue
    
result_df = pd.DataFrame(results)
result_df.set_index('id', inplace=True)
PKLReader.save(result_df, '/data0/matc/d3output/qwen2_5_7b_alpaca/ds/result.pkl')
    

    