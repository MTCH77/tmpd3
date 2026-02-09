import torch
import torch.nn as nn
from src.llmtuner.data import Role
from time import time

self_Fluency_prompt=(
    "You are tasked with evaluating the sample based on whether it meets all the following criteria.:\n"
    "- Fluency: Is the [Response] coherent and free from irrelevant content or nonsensical marks?\n"
    "\"\"\"\n"
    "[Query]\n{instruction}\n"
    "[Response]\n{response}\n"
    "\"\"\"\n"
    # "Please review the sample and assign a quality score of 0 (bad) or 1 (good). \n"
    "Please review the sample and assign a quality score from 1 to 5 using this scale: \n"
    "1 - Very poor \n"
    "2 - Poor \n"
    "3 - Fair \n"
    "4 - Good \n"
    "5 - Excellent \n"

)

self_Accuracy_prompt=(
    "You are tasked with evaluating the sample based on whether it meets all the following criteria.:\n"
    "- Accuracy: Does the [Response] correctly answer the [Query] without providing false information?\n"
    "\"\"\"\n"
    "[Query]\n{instruction}\n"
    "[Response]\n{response}\n"
    "\"\"\"\n"
    # "Please review the sample and assign a quality score of 0 (bad) or 1 (good). \n"
    "Please review the sample and assign a quality score from 1 to 5 using this scale: \n"
    "1 - Very poor \n"
    "2 - Poor \n"
    "3 - Fair \n"
    "4 - Good \n"
    "5 - Excellent \n"
)

self_Clarity_prompt=(
    "You are tasked with evaluating the sample based on whether it meets all the following criteria.:\n"
    "- Clarity: Is the [Response] clear and logically structured?\n\n"
    "\"\"\"\n"
    "[Query]\n{instruction}\n"
    "[Response]\n{response}\n"
    "\"\"\"\n"
    # "Please review the sample and assign a quality score of 0 (bad) or 1 (good). \n"
    "Please review the sample and assign a quality score from 1 to 5 using this scale: \n"
    "1 - Very poor \n"
    "2 - Poor \n"
    "3 - Fair \n"
    "4 - Good \n"
    "5 - Excellent \n"
)

self_quality_prompt=(
    "You are tasked with evaluating the sample based on whether it meets all the following criteria.:\n"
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

new_prompt_Accuracy = (
    "You are a rigorous expert in evaluating mathematical problem-solving processes. Please assess the given mathematical problem-solving process (Chain-of-Thought) on a scale of 1-5 (5=optimal) based on the following dimension:\n"
    "- Fluency: Is the [Response] coherent and free from irrelevant content or nonsensical marks?\n"
    "- Process Accuracy: Is every intermediate step of the [Response] rigorous and correct?"
    "\"\"\"\n"
    "[Query]\n{instruction}\n"
    "[Response]\n{response}\n"
    "\"\"\"\n"
    "Please review the sample and assign a quality score from 1 to 5 using this scale: \n"
)
new_prompt_Clarity=(
    "You are tasked with evaluating the sample based on whether it meets all the following criteria.:\n"
    "- Clarity: Is the [Response] clear and logically structured?\n\n"
    "\"\"\"\n"
    "[Query]\n{instruction}\n"
    "[Response]\n{response}\n"
    "\"\"\"\n"
    # "Please review the sample and assign a quality score of 0 (bad) or 1 (good). \n"
    "Please review the sample and assign a quality score from 1 to 5 using this scale: \n"
    "1 - Very poor \n"
    "2 - Poor \n"
    "3 - Fair \n"
    "4 - Good \n"
    "5 - Excellent \n"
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
        text = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=True )
        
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

        logits, scores, losses, entropys = outputs.logits, [], [], []
        vsize = logits.shape[-1]
        b_start = time()
        for i in range(response_start_pos, input_ids.shape[-1]):
            prob_dist = torch.softmax(logits[:, i-1], dim=-1)
            log_prob_dist = torch.log(prob_dist)
            loss = -log_prob_dist[:,labels[:, i]]
            ent = -torch.sum(prob_dist * log_prob_dist, dim=-1)
            score = sigmoid_weight(loss, t=1) * max(1 - ent/torch.sqrt(torch.log(torch.tensor(vsize))), 0)
            scores.append(score)
            losses.append(loss)
            entropys.append(ent)
        b_end = time()
        print(f"Score calculation time: {b_end - b_start:.4f} seconds")
        func = lambda x: torch.cat(x).squeeze().mean() if len(x) > 0 else torch.tensor(torch.nan)
        st, l, h = list(map(func, [scores, losses, entropys]))
        if torch.isnan(l):
            ss = torch.tensor(torch.nan)
        else:
            ss = sigmoid_weight(l, t=1) * max(1 - h/torch.sqrt(torch.log(torch.tensor(vsize))), 0)

        result.update({"embedding": embedding.cpu(), "l": float(l.cpu()), "h": float(h.cpu()), "lenout": float(lenout.cpu())})
        result.update({"score_t": float(st.cpu()), "score_s": float(ss.cpu())})

    else:
        # neg_ids, pos_ids = tokenizer.encode("0")[-1], tokenizer.encode("1")[-1]
        # sq_prompt = self_quality_prompt.format(instruction=instruction, response=response)
        # sq_messages = [{"role": Role.USER, "content": sq_prompt},
        #         {"role": Role.ASSISTANT, "content": "Quality score (0 or 1): <res>"}]
        # sq_text = tokenizer.apply_chat_template(sq_messages, tokenize=False)
        # sq_text = sq_text.split("<res>")[0]
        # sq_inputs = tokenizer(sq_text, return_tensors="pt", truncation=True, max_length=max_length).to(model.device)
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
        # sq = torch.softmax(sq_logits, dim=-1)[0, 1]
        # sq_logits = sq_logits.squeeze()
        # result.update({"sq_logits": sq_logits, "score_q": sq})
        
        # neg_ids, pos_ids = tokenizer.encode("0")[-1], tokenizer.encode("1")[-1]
        token_1_ids, token_2_ids, token_3_ids, token_4_ids, token_5_ids = tokenizer.encode("1")[-1], tokenizer.encode("2")[-1], tokenizer.encode("3")[-1], tokenizer.encode("4")[-1], tokenizer.encode("5")[-1]
        
        sq_prompts = [self_Fluency_prompt.format(instruction=instruction, response=response), 
                     self_Accuracy_prompt.format(instruction=instruction, response=response), 
                     self_Clarity_prompt.format(instruction=instruction, response=response)]
        sq_messages = [[{"role": Role.USER, "content": sq_prompt},
                {"role": Role.ASSISTANT, "content": "Quality score (1, 2, 3, 4 or 5): <res>"}] for sq_prompt in sq_prompts]
        sq_text = [tokenizer.apply_chat_template(m, tokenize=False, enable_thinking=False ) for m in sq_messages]
        sq_text = [t.split("<res>")[0] for t in sq_text]
        sq_inputs = tokenizer(sq_text, return_tensors="pt", truncation=True, padding=True, padding_side='left', max_length=max_length).to(model.device)
        sq_input_ids = sq_inputs.input_ids
        a_start = time() 
        sq_output = model.generate(
            inputs=sq_input_ids,
            max_new_tokens=1,
            output_scores=True, 
            return_dict_in_generate=True,
            do_sample=False, 
            top_k=0,
            top_p=1.0
        )
        a_end = time()
        # print(f"Self-quality model inference time: {a_end - a_start:.4f} seconds")
        # sq_logits = sq_output.scores[0][:, [neg_ids, pos_ids]] 
        sq_logits = sq_output.scores[0][:, [token_1_ids, token_2_ids, token_3_ids, token_4_ids, token_5_ids]] 
        # sqs = [torch.softmax(sq_logits[i:i+1], dim=-1)[0, 1] for i in range(len(sq_logits))]
        sqs = [[torch.softmax(sq_logits[i:i+1], dim=-1)[0, j] for j in range(5)] for i in range(len(sq_logits))]
        sq_logits = [logit.squeeze() for logit in sq_logits]
        # result = {"sf_logits": sq_logits[0].cpu().tolist(), "score_f": float(sqs[0].cpu()),
        #           "sa_logits": sq_logits[1].cpu().tolist(), "score_a": float(sqs[1].cpu()),
        #           "sc_logits": sq_logits[2].cpu().tolist(), "score_c": float(sqs[2].cpu())}
        
        result = {"sf_logits": sq_logits[0].cpu().tolist(), "score_f": [float(i.cpu())for i in sqs[0]],
                  "sa_logits": sq_logits[1].cpu().tolist(), "score_a": [float(i.cpu())for i in sqs[1]],
                  "sc_logits": sq_logits[2].cpu().tolist(), "score_c": [float(i.cpu())for i in sqs[2]]}
    
    for k, v in result.items():
        try:
            result[k] = v.cpu()
        except:
            pass
        
        # 并行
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