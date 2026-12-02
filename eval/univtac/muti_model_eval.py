import subprocess

if __name__ == "__main__":
    task_list = [
        "task0",
    ]
    for task in task_list:
        command = [
            "python",
            "muti_eval_univtac_onebyone.py",
            "--n", "4",
            "--total-num", "100",
            "--runner", task,
            "--summary", "summary.txt",
            "--same-seed",
        ]
        returncode = subprocess.run(command).returncode
        if returncode != 0:
            print(f"Task {task} failed with return code {returncode}")
            continue