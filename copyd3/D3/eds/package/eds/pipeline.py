import os
import re
import sys
import time
import shutil
import hashlib
import requests
import argparse
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

work_dir = str(Path(__file__).parent.absolute())

def parse_args(args=None, transformers_args=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", "-exp", type=str, default=None)
    parser.add_argument("--startid", "-s", type=int, default=0)
    parser.add_argument("--message", "-m", type=str, default=None)
    args = parser.parse_args(args)
    return args

class JobTaskStatus:
    def __init__(self):
        self.status_url = None
        self.user_id = None
        self.x_Job_openapi_token = None
        self.x_Job_openapi_secret = None
        self.listen_task_ids = []
    
    @property
    def x_Job_openapi_sign(self):
        current_time = datetime.now().strftime("%Y%m%d%H%M")
        sign_string = f"{current_time}-{self.x_Job_openapi_token}-{self.x_Job_openapi_secret}"
        md5_hash_sign = hashlib.md5(sign_string.encode()).hexdigest()
        return md5_hash_sign
    
    @property
    def headers(self):
        return {
            "accept": "application/json",
            "user-id": self.user_id,
            "x-Job-openapi-token": self.x_Job_openapi_token,
            "x-Job-openapi-sign": self.x_Job_openapi_sign
        }

    def query(self, task_id):
        get_url = self.status_url.format(task_id=task_id)
        response = requests.get(get_url, headers=self.headers)
        if response.status_code == 200:
            status = response.json()["data"]["task"]["status"]
            return status
        return False

    def listen(self, task_ids):
        self.listen_timestamp = time.time()
        self.listen_task_ids = task_ids

    @property
    def wait_time_from_listen(self):
        td = int(time.time() - self.listen_timestamp)
        return str(timedelta(seconds=td))
    
    def wait(self, check_interval=200):
        while self.listen_task_ids:
            check_timestamp = time.time()
            while((time.time() - check_timestamp) < check_interval):
                time.sleep(1)
                print(f'\r [NTS] >> Waiting for {len(self.listen_task_ids)} task(s) to complete: {self.wait_time_from_listen} seconds ...', end='')
            
            for task_id in self.listen_task_ids[:]:
                try:
                    status = self.query(task_id)
                except:
                    print("[NTS] >> Request error. skip ...")
                    continue
                # print(status, end=" ")
                if status == "success":
                    self.listen_task_ids.remove(task_id)
                elif status == "failed":
                    raise RuntimeError("job task failed!")
                elif status == "killed":
                    exit()

        print("\n")

class Pipeline:
    def __init__(self, args):
        self.args = args
        exp_name = args.exp_name
        self.nts = JobTaskStatus()
        self.task_list = []
        if exp_name is None:
            self.get_exp_info(exp_name)
            self.logging(f"Create new exp [{self.exp_name}]")
            self.create_exp()
        else:
            self.logging(f"Load exist exp [{exp_name}]")
            exp_dir = os.path.join(work_dir, "exps", exp_name)
            assert os.path.exists(exp_dir), f"exp [{exp_name}] dir does not exist"
            self.get_exp_info(exp_dir)
        
        if self.args.message:
            with open(os.path.join(self.exp_dir, "exp_readme.txt"), "w") as file:
                file.write(self.args.message)
    
    def logging(self, message):
        print(f"[Pipeline] >> {message}")

    def get_exp_info(self, exp_dir):
        if exp_dir is None:
            exp_dir = os.path.join(work_dir, "base")
            self.base_dir = exp_dir
        
        with open(os.path.join(exp_dir, "scripts", "exp_config.sh")) as f:
            file_content = f.read()
        
        attrs = ["exp_name", "num_ver"]
        for attr in attrs:
            match = re.search(rf'^{attr}=(.*)', file_content, re.MULTILINE | re.IGNORECASE)
            assert match, f"{attr} not found"
            setattr(self, attr, eval(match.group(1)))

        self.exp_dir = os.path.join(work_dir, "exps", self.exp_name)
    
    def copytree(self, src, dst, exclude_dirs=["notebook", "__pycache__"]):
        if exclude_dirs is None:
            exclude_dirs = []

        if not os.path.exists(dst):
            os.makedirs(dst)

        for item in os.listdir(src):
            if item not in exclude_dirs:
                s = os.path.join(src, item)
                d = os.path.join(dst, item)
                if os.path.isdir(s):
                    self.copytree(s, d, exclude_dirs)
                else:
                    shutil.copy(s, d)

    def create_exp(self):
        # assert not os.path.exists(self.exp_dir), f"exp [{self.exp_name}] already exists!"
        if os.path.exists(self.exp_dir):
            self.logging(f"!!! SKIP Copy exp dir ")
            return 
        self.logging(f"Copy exp dir ...\nSRC: {self.base_dir}\nDST: {self.exp_dir}")
        self.copytree(self.base_dir, self.exp_dir)


    def execute(self, cmd, full_prefix=True):
        cmd = f"bash {self.exp_dir}/scripts/{cmd}" if full_prefix else cmd
        self.logging(f"Excuting command:\n{cmd}")

        process = subprocess.Popen(
            cmd, 
            shell=True, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.PIPE, 
            text=True, 
            bufsize=1
        )

        self.logging("-------- [ Execute Output ] -----------------------")
        with process.stdout as pipe:
            for line in pipe:
                print(line, end='')
        self.logging("---------------------------------------------------")

        process.wait()

        stderr = process.stderr.read()
        if process.returncode != 0:
            print(stderr)
            raise RuntimeError()

        if "job" in cmd:
            task_ids = re.findall(r'view\?task_id=([0-9a-zA-Z]+)', stderr)
            assert task_ids, f"job task_id not find when excuting [{cmd}]\n{stderr}"
            self.nts.listen(task_ids)
        self.nts.wait()

    def add_task(self, cmd):
        self.task_list.append(cmd)

    def run(self):
        self.run_timestamp = time.time()

        num_tasks = len(self.task_list)
        tasks = list(zip(range(num_tasks), self.task_list))
        for cid, cmd in tasks[self.args.startid:]:
            cmd = self.task_list[cid]
            execute_success = False
            while not execute_success:
                try:
                    print(cmd)
                    print("##########################################################")
                    self.execute(cmd)
                    execute_success = True
                except RuntimeError:
                    self.logging("Task is going to retry!")
                    time.sleep(5)
                    continue
                except KeyboardInterrupt:
                    self.logging("KeyboardInterrupt received, exiting.")
                    exit(1)

        td = int(time.time() - self.run_timestamp)
        self.logging(f"Pipeline total running time: {str(timedelta(seconds=td))}")

    def compile_tasks(self):
        self.add_task(f"entry_main.sh sel_warm 0")
        # self.add_task(f"copy_v100.sh")
        self.add_task(f"entry_main.sh cal_data 0")
        self.add_task(f"sft.sh 100")
        self.add_task(f"sft.sh 0")

        for ver in range(1, self.num_ver+1):
            self.add_task(f"entry_main.sh cal_data {ver}")
            self.add_task(f"entry_main.sh sel_data {ver}")
            self.add_task(f"sft.sh {ver}")

        self.add_task(f"sft_parallel.sh")

        test_datas = ["wizard", "sinstruct", "vicuna", "koala", "lima"]

        for test in test_datas:
            self.add_task(f"generate.sh test {test}")
            self.add_task(f"entry_main.sh gen_pw_data {test}")
            self.add_task(f"generate.sh pweval {test}")
            self.add_task(f"entry_main.sh pw_result {test}")

if __name__ == "__main__":
    args = parse_args()
    p = Pipeline(args=args)
    p.compile_tasks()
    p.run()