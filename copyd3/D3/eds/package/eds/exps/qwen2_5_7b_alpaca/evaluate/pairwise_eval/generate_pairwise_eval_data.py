import os
import argparse

from ...utils.tools import load_json_data, save_json_data, parse_args

def main(args=None):
    args = parse_args(args=args)
    test_data = load_json_data(args.test_data_path)
    output1 = load_json_data(args.test_output_path)
    output2 = load_json_data(args.test_output_path2)
    
    system_prompt = "You are a helpful and precise assistant for checking the quality of the answer."
    eval_instruction = ("We would like to request your feedback on the performance of two AI assistants "
                   "in response to the user question displayed above.\n"
                   "Please rate the helpfulness, relevance, accuracy, level of details of their responses. "
                   "Each assistant receives an overall score on a scale of 1 to 10, where a higher score "
                   "indicates better overall performance. Please first output a single line containing "
                   "only two values indicating the scores for Assistant 1 and 2, respectively. The two "
                   "scores are separated by a space. In the subsequent line, please provide a comprehensive "
                   "explanation of your evaluation, avoiding any potential bias and ensuring that the order "
                   "in which the responses were presented does not affect your judgment.\n")
    
    pairwise_eval_data = []
    for data, out1, out2 in zip(test_data, output1, output2):
        assert data[args.test_prompt_column] == out1[args.test_prompt_column] and  data[args.test_prompt_column] == out2[args.test_prompt_column]
        eval_prompt = ("[Question]\n"
                  f"{data[args.test_prompt_column]}\n"
                  "[The Start of Assistant 1's Answer]\n"
                  f"{out1['predict']}\n"
                  "[The End of Assistant 1's Answer]\n"
                  "[The Start of Assistant 2's Answer]\n"
                  f"{out2['predict']}\n"
                  "[The End of Assistant 2's Answer]\n\n") + eval_instruction
        pairwise_eval_data.append({
            "user_prompt": system_prompt + "\n" + eval_prompt,
            "swap": False
        })
        eval_prompt = ("[Question]\n"
                  f"{data[args.test_prompt_column]}\n"
                  "[The Start of Assistant 1's Answer]\n"
                  f"{out2['predict']}\n"
                  "[The End of Assistant 1's Answer]\n"
                  "[The Start of Assistant 2's Answer]\n"
                  f"{out1['predict']}\n"
                  "[The End of Assistant 2's Answer]\n\n") + eval_instruction
        pairwise_eval_data.append({
            "user_prompt": system_prompt + "\n" + eval_prompt,
            "swap": True
        })
        
    # print(pairwise_eval_data[0]["system_prompt"])
    print(pairwise_eval_data[0]["user_prompt"])
    save_json_data(pairwise_eval_data, args.pwe_data_path)