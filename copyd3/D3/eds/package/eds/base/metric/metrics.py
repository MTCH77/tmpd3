import torch
import torch.nn as nn
from src.llmtuner.data import Role

self_quality_prompt=(
    "You are tasked with evaluating the sample based on whether it meets all the following criteria.:\n"
    "- Fluency: Is the [Response] coherent and free from irrelevant content or nonsensical marks?\n"
    "- Accuracy: Does the [Response] correctly answer the [Query] without providing false information?\n"
    "- Clarity: Is the [Response] clear and logically structured?\n\n"
    "\"\"\"\n"
    "[Query]\n{instruction}\n"
    "[Response]\n{response}\n"
    "\"\"\"\n"
    "Please review the sample and assign a quality score of 0 (bad) or 1 (good).\n"
    # "Quality score (0 or 1): "
)

def sigmoid_weight(x, t=5):
    # return x
    return (1 / (1 + torch.exp(-x/t)) - 0.5) * 2

@torch.inference_mode
def get_forward_result_D3(sample, tokenizer, model, max_length, only_sq=False):

    instruction = sample["instruction"] + (f"\n{sample['input']}" if sample["input"] else "")
    response = sample["output"]
    result = {}

    if not only_sq:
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

        embedding = outputs.hidden_states[-1].mean(dim=1).squeeze()
        lenout = (labels[0] != -100).sum()

        logits, scores, losses, entropys = outputs.logits, [], [], []
        vsize = logits.shape[-1]
        for i in range(response_start_pos, input_ids.shape[-1]):
            prob_dist = torch.softmax(logits[:, i-1], dim=-1)
            log_prob_dist = torch.log(prob_dist)
            loss = -log_prob_dist[:,labels[:, i]]
            ent = -torch.sum(prob_dist * log_prob_dist, dim=-1)
            score = sigmoid_weight(loss, t=1) * max(1 - ent/torch.sqrt(torch.log(torch.tensor(vsize))), 0)
            scores.append(score)
            losses.append(loss)
            entropys.append(ent)

        func = lambda x: torch.cat(x).squeeze().mean() if len(x) > 0 else torch.tensor(torch.nan)
        st, l, h = list(map(func, [scores, losses, entropys]))
        if torch.isnan(l):
            ss = torch.tensor(torch.nan)
        else:
            ss = sigmoid_weight(l, t=1) * max(1 - h/torch.sqrt(torch.log(torch.tensor(vsize))), 0)

        result.update({"embedding": embedding, "l": l, "h": h, "lenout": lenout})
        result.update({"score_t": st, "score_s": ss})

    else:
        neg_ids, pos_ids = tokenizer.encode("0")[-1], tokenizer.encode("1")[-1]
        sq_prompt = self_quality_prompt.format(instruction=instruction, response=response)
        sq_messages = [{"role": Role.USER, "content": sq_prompt},
                {"role": Role.ASSISTANT, "content": "Quality score (0 or 1): <res>"}]
        sq_text = tokenizer.apply_chat_template(sq_messages, tokenize=False)
        sq_text = sq_text.split("<res>")[0]
        sq_inputs = tokenizer(sq_text, return_tensors="pt", truncation=True, max_length=max_length).to(model.device)
        sq_input_ids = sq_inputs.input_ids
        sq_output = model.generate(
            inputs=sq_input_ids,
            max_new_tokens=1,
            output_scores=True, 
            return_dict_in_generate=True,
            do_sample=False, 
            top_k=0,
            top_p=1.0
        )
        sq_logits = sq_output.scores[0][:, [neg_ids, pos_ids]]
        sq = torch.softmax(sq_logits, dim=-1)[0, 1]
        sq_logits = sq_logits.squeeze()
        result.update({"sq_logits": sq_logits, "score_q": sq})
    
    for k, v in result.items():
        try:
            result[k] = v.cpu()
        except:
            pass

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