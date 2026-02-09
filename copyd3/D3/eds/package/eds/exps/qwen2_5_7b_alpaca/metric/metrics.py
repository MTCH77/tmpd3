import torch
import torch.nn as nn
from src.llmtuner.data import Role
from time import time

self_quality_prompt=(
    "You are tasked with evaluating the sample based on whether it meets all the following criteria.\n"
    "- Fluency: Is the [Response] coherent and free from irrelevant content or nonsensical marks?\n"
    "- Accuracy: Does the [Response] correctly answer the [Query] without providing false information?\n"
    "- Clarity: Is the [Response] clear and logically structured?\n\n"
    "\"\"\"\n"
    "[Query]\n{instruction}\n"
    "[Response]\n{response}\n"
    "\"\"\"\n"
    "Please review the sample and assign a quality score of 0 (bad) or 1 (good). \n"
    # "You should only output the score without any additional text.\n"
    # "Quality score (0 or 1): "
)
math_quality_prompt=(
    "You are tasked with evaluating the sample based on whether it meets all the following criteria.:\n"
    "- Structural Organization: Does the solution show adaptive granularity (detailed steps for complex parts, concise for simple steps)? Is there clear logical flow between steps?\n"
    "- Verification Rigor: Does the solution contain frequent self-checks (e.g., 'Let me verify this calculation...')? Are intermediate results validated before proceeding?\n"
    "- Cognitive Scaffolding: Does it introduce concepts progressively? Are key insights explicitly highlighted at critical junctures?\n"
    "- Clarity: Is the [Response] clear and logically structured?\n\n"
    "\"\"\"\n"
    "[Query]\n{instruction}\n"
    "[Response]\n{response}\n"
    "\"\"\"\n"
    "Please review the sample and assign a quality score of 0 (bad) or 1 (good). \n"
)
math_quality_prompt=(
    "You are tasked with evaluating the sample based on whether it meets all the following criteria.:\n"
    "- Correctness: Does the content of the Response correspond to the Query, and does it correctly address the issues raised in the Query?"
    "- Structural Organization: Does the solution show adaptive granularity (detailed steps for complex parts, concise for simple steps)? Is there clear logical flow between steps?\n"
    "- Verification Rigor: Does the solution contain frequent self-checks (e.g., 'Let me verify this calculation...')? Are intermediate results validated before proceeding?\n"
    "- Cognitive Scaffolding: Does it introduce concepts progressively? Are key insights explicitly highlighted at critical junctures?\n"
    "- Clarity: Is the [Response] clear and logically structured?\n\n"
    "\"\"\"\n"
    "[Query]\n\n\n{instruction}\n\n\n"
    "-----"
    "[Response]\n\n\n{response}\n\n\n"
    "\"\"\"\n\n"
    "Please review the sample and assign a quality score from 1(bad) to 5(good). \n"
)  
    

def sigmoid_weight(x, t=5):
    # return x
    return (1 / (1 + torch.exp(-x/t)) - 0.5) * 2

@torch.inference_mode
def get_forward_result_D3(sample, tokenizer, model, max_length, only_sq=False):

    instruction = sample["instruction"] + (f"\n{sample['input']}" if sample["input"] else "")
    response = sample["output"]
    result = {}
    # instruction = [i["instruction"] + (f"\n{i['input']}" if i["input"] else "") for i in sample]
    # response = [i["output"] for i in sample]
    # result = {}
    if not only_sq:
        messages = [{"role": Role.USER, "content": instruction},
                    {"role": Role.ASSISTANT, "content": response}]
        text = tokenizer.apply_chat_template(messages, tokenize=False,enable_thinking=False ,)
        
        model_inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to(model.device)
        prompt_text = text[:text.rfind(response[:100])]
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

        logits, scores, losses, entropys = outputs.logits, [], [], []
        vsize = logits.shape[-1]
        labels = labels.detach()
        # print(logits.shape)
        
        # t_0 = time()
        vsize_log_sqrt = torch.sqrt(torch.log(torch.tensor(vsize)))
        # print(logits[:response_start_pos].shape)
        prob_dist_all = torch.softmax(logits[:,response_start_pos-1:-1], dim=-1)
        log_prob_dist_all = torch.log(prob_dist_all)
        # print(log_prob_dist_all[0].shape, labels[:,response_start_pos:][0].shape)
        loss_all = -log_prob_dist_all[0].gather(1,labels[:,response_start_pos:][0].unsqueeze(-1)).squeeze(-1)
        # print(loss_all.shape)
        ent_all = -prob_dist_all * log_prob_dist_all
        ent_all = torch.sum(ent_all,dim=-1)
        # print(f'ent_all shape{ent_all.shape}')
        score_all = sigmoid_weight(loss_all, t=1) * torch.clamp(1 - ent_all/vsize_log_sqrt, 0)
        # b_start = time()
        # for i in range(response_start_pos, input_ids.shape[-1]):
        #     prob_dist = torch.softmax(logits[:, i-1], dim=-1)
        #     log_prob_dist = torch.log(prob_dist)
        #     loss = -log_prob_dist[:,labels[:, i]]
        #     ent = -torch.sum(prob_dist * log_prob_dist, dim=-1)
        #     ent = torch.nan_to_num(ent,nan=0.0)
        #     score = sigmoid_weight(loss, t=1) * max(1 - ent/torch.sqrt(torch.log(torch.tensor(vsize))), 0)
        #     scores.append(score)
        #     losses.append(loss)
        #     entropys.append(ent)
        # b_end = time()
        
        # print(f"Computer entropys time: {b_end - b_start:.4f} seconds")

        # c_start = time()
        func = lambda x: torch.cat(x).squeeze().mean() if len(x) > 0 else torch.tensor(torch.nan)
        st, l, h = list(map(func, [[score_all], [loss_all], [ent_all]]))
        if torch.isnan(l):
            ss = torch.tensor(torch.nan)
        else:
            ss = sigmoid_weight(l, t=1) * max(1 - h/torch.sqrt(torch.log(torch.tensor(vsize))), 0)
        # c_end = time()
        # print(f'time: {c_end - c_start:.4f} seconds')

        result.update({"embedding": embedding, "l": l, "h": h, "lenout": lenout})
        result.update({"score_t": st, "score_s": ss})

    elif only_sq ==1:
        neg_ids, pos_ids = tokenizer.encode("0")[-1], tokenizer.encode("1")[-1]
        sq_prompt = self_quality_prompt.format(instruction=instruction, response=response)
        sq_messages = [{"role": Role.USER, "content": sq_prompt},
                {"role": Role.ASSISTANT, "content": "Quality score (0 or 1): <res>"}]
        sq_text = tokenizer.apply_chat_template(sq_messages, tokenize=False)
        sq_text = sq_text.split("<res>")[0]
        sq_inputs = tokenizer(sq_text, return_tensors="pt", truncation=True, max_length=max_length).to(model.device)
        sq_input_ids = sq_inputs.input_ids
        # a_start = time()
        sq_output = model.generate(
            inputs=sq_input_ids,
            max_new_tokens=1,
            output_scores=True, 
            return_dict_in_generate=True,
            do_sample=False, 
            top_k=0,
            top_p=1.0
        )
        # a_end = time()
        # print(f"Self-quality model inference time: {a_end - a_start:.4f} seconds")
        sq_logits = sq_output.scores[0][:, [neg_ids, pos_ids]]
        sq = torch.softmax(sq_logits, dim=-1)[0, 1]
        sq_logits = sq_logits.squeeze()
        result.update({"sq_logits": sq_logits, "score_q": sq})
    elif only_sq == 2:
        # neg_ids, pos_ids = tokenizer.encode("0")[-1], tokenizer.encode("1")[-1]
        # sq_prompt = math_quality_prompt.format(instruction=instruction, response=response)
        # sq_messages = [{"role": Role.USER, "content": sq_prompt},
        #         {"role": Role.ASSISTANT, "content": "Quality score (0 or 1): <res>"}]
        # sq_text = tokenizer.apply_chat_template(sq_messages, tokenize=False)
        # sq_text = sq_text.split("<res>")[0]
        # sq_inputs = tokenizer(sq_text, return_tensors="pt", truncation=True, max_length=max_length).to(model.device)
        # sq_input_ids = sq_inputs.input_ids
        # # a_start = time()
        # sq_output = model.generate(
        #     inputs=sq_input_ids,
        #     max_new_tokens=1,
        #     output_scores=True, 
        #     return_dict_in_generate=True,
        #     do_sample=False, 
        #     top_k=0,
        #     top_p=1.0
        # )
        # # a_end = time()
        # # print(f"Self-quality model inference time: {a_end - a_start:.4f} seconds")
        # sq_logits = sq_output.scores[0][:, [neg_ids, pos_ids]]
        # sq = torch.softmax(sq_logits, dim=-1)[0, 1]
        # sq_logits = sq_logits.squeeze()
        # result.update({"sq_logits": sq_logits, "score_q": sq})
        token_1_ids, token_2_ids, token_3_ids, token_4_ids, token_5_ids = tokenizer.encode("1")[-1], tokenizer.encode("2")[-1], tokenizer.encode("3")[-1], tokenizer.encode("4")[-1], tokenizer.encode("5")[-1]
        sq_prompt = math_quality_prompt.format(instruction=instruction, response=response)
        sq_messages = [{"role": Role.USER, "content": sq_prompt},
                {"role": Role.ASSISTANT, "content": "Quality score (1, 2, 3, 4 or 5): <res>"}]
        sq_text = tokenizer.apply_chat_template(sq_messages, tokenize=False)
        sq_text = sq_text.split("<res>")[0]
        sq_inputs = tokenizer(sq_text, return_tensors="pt", truncation=True, max_length=max_length).to(model.device)
        sq_input_ids = sq_inputs.input_ids
        # a_start = time()
        sq_output = model.generate(
            inputs=sq_input_ids,
            max_new_tokens=1,
            output_scores=True, 
            return_dict_in_generate=True,
            do_sample=False, 
        )
        sq_logits = sq_output.scores[0][:, [token_1_ids, token_2_ids, token_3_ids, token_4_ids, token_5_ids]] 
        sq = torch.softmax(sq_logits/5, dim=-1)[0].detach().cpu()
        score = sum([(i+1) * s for i, s in enumerate(sq)])*max(torch.sqrt(sq)) / 5
        result = {'score':float(score),'sf_logits':[float(s) for s in sq]}
    for k, v in result.items():
        try:
            result[k] = v.cpu()
        except:
            pass
        # neg_ids, pos_ids = tokenizer.encode("0")[-1], tokenizer.encode("1")[-1]
        # sq_prompt = [self_quality_prompt.format(instruction=i, response=r) for i,r in zip(instruction, response)]
        # sq_messages = [[{"role": Role.USER, "content": i},
        #                 {"role": Role.ASSISTANT, "content": "Quality score (0 or 1): <res>"}
        #                 ] for i in sq_prompt]
        # sq_text = [tokenizer.apply_chat_template(m, tokenize=False, enable_thinking=False ) for m in sq_messages]
        # sq_text = [t.split("<res>")[0] for t in sq_text]
        # sq_inputs = tokenizer(sq_text, return_tensors="pt", truncation=True, padding=True,padding_side='left', max_length=max_length).to(model.device)
        # sq_input_ids = sq_inputs.input_ids
        # a_start = time() 
        # sq_output = model.generate(
        #     inputs=sq_input_ids,
        #     max_new_tokens=1,
        #     output_scores=True, 
        #     return_dict_in_generate=True,
        #     do_sample=False, 
        #     top_k=0,
        #     top_p=1.0
        # )
        # a_end = time()
        # print(f"Self-quality model inference time: {a_end - a_start:.4f} seconds")
        # sq_logits = sq_output.scores[0][:, [neg_ids, pos_ids]] 
        # sqs = [torch.softmax(sq_logits[i:i+1], dim=-1)[0, 1] for i in range(len(sq_logits))]
        # sq_logits = [logit.squeeze() for logit in sq_logits]
        # result = [{"sq_logits": sq_logit.cpu().tolist(), "score_q": float(sq.cpu())} for sq_logit, sq in zip(sq_logits, sqs)]
        

    return result

def get_forward_result_PPL(sample, tokenizer, model, max_length):

    instruction = sample["instruction"] + (f"\n{sample['input']}" if sample["input"] else "")
    response = sample["output"]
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
    
    outputs = model(input_ids, labels=labels, output_hidden_states=True)
    l = outputs.loss.cpu().item()

    result.update({"l": l})

    return result

def get_forward_result_IFD(sample, tokenizer, model, max_length):

    instruction = ""
    response = sample["output"]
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
    
    outputs = model(input_ids, labels=labels, output_hidden_states=True)
    l1 = outputs.loss.cpu().item()

    l2 = get_forward_result_PPL(sample, tokenizer, model, max_length)["l"]

    result.update({"IFD": l2/l1})

    return result

@torch.inference_mode
def get_forward_result(sample, tokenizer, model, max_length, only_sq=False, method="D3"):
    if method.startswith("D3"):
        return get_forward_result_D3(sample, tokenizer, model, max_length, only_sq)
    elif method == "RANDOM":
        return {}
    elif method == "PPL":
        return get_forward_result_PPL(sample, tokenizer, model, max_length)
    elif method == "IFD":
        return get_forward_result_IFD(sample, tokenizer, model, max_length)
    
    raise RuntimeError(f"Unsupported selection methed {method}")