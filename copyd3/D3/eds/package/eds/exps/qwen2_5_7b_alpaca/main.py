import os
import sys
import importlib
from pathlib import Path

work_dir = str(Path(__file__).parent.absolute())
sys.path.append('/lamda12/matc/code/D3/eds/package')
print("ADD PATH >> ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
base_package = work_dir[work_dir.find(""):].replace("\\", ".").split(':')[-1][27:]
print(f"[Main.py] >> Base package: {base_package}")
base_package = 'eds.exps.qwen2_5_7b_alpaca'

def import_module(module_name):
    print(os.getcwd())
    module = importlib.import_module(f'{base_package}.{module_name}')
    return module

if __name__ == "__main__":
    if len(sys.argv) > 1:
        opt, args = sys.argv[1], sys.argv[2:]
        if opt == "sel_warm":
            sel_warm = import_module("src.sel_warm")
            sel_warm.main(args)
        elif opt == "cal_data":
            cal_data = import_module("src.cal_data")
            cal_data.main(args)
        elif opt == "sel_data":
            sel_data = import_module("src.sel_data")
            sel_data.main(args)   
        elif opt == "gen_pw_data":
            gen_pw_data = import_module("evaluate.pairwise_eval.generate_pairwise_eval_data")
            gen_pw_data.main(args)
        elif opt == "pw_result":
            pw_result = import_module("evaluate.pairwise_eval.process_eval_result")
            pw_result.main(args)
        elif opt == "pairwise_eval_gpt":
            pairwise_eval_gpt = import_module("evaluate.pairwise_eval.gpt_pairwise_eval")
            pairwise_eval_gpt.main(args)
        else:
            print(f"Usage: not support {opt}")
            
    else:
        print("Usage: illegal args")