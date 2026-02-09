import os
import argparse

from ...utils.tools import load_json_data, save_json_data, parse_args

def main(args=None):
    args = parse_args(args=args)
    result_data = load_json_data(args.pwe_result_path)
    win, tie, lose = 0, 0, 0
    error = 0
    for data in result_data:
        eval_result = data["predict"].split("\n")[0].split(" ")
        try:
            score1, score2 = int(eval_result[0]), int(eval_result[1])
        except:
            error += 1
            continue
        if data["swap"]: 
            score1, score2 = score2, score1
        if score1 > score2:
            win += 1
        elif score1 == score2:
            tie += 1
        else:
            lose += 1
    win_score = (win - lose) / len(result_data) + 1
    win, tie, lose = map(lambda x: x/(len(result_data)), [win, tie, lose])
    print(f"Budget[{args.budget:.2f}] - Win: {win:.2f}, Tie: {tie:.2f}, lose: {lose:.2f}, Win score: {win_score:.2f}, Error: {error}/{len(result_data)}")
