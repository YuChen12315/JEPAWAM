import os
import pandas as pd
import random
from collections import defaultdict

def split_train_test(data_path, test_samples_per_task=4):
    """
    划分训练集和测试集，每个任务在测试集中包含指定数量的样本
    
    Args:
        data_path: 数据目录路径
        test_samples_per_task: 每个任务在测试集中的样本数
    
    Returns:
        train_files: 训练集文件列表
        test_files: 测试集文件列表
    """
    # 首先统计每个任务的样本
    task_samples = defaultdict(list)
    
    for i in sorted(os.listdir(data_path)):
        pkl = os.path.join(data_path, i, 'episode_info.pkl')
        task = pd.read_pickle(pkl).loc[0, 'task']
        task_samples[task].append(i)
    
    # 划分训练集和测试集
    train_files = []
    test_files = []
    
    for task, samples in task_samples.items():
        # 确保每个任务至少有足够的样本
        if len(samples) >= test_samples_per_task:
            # 随机选择测试样本
            test_samples = random.sample(samples, test_samples_per_task)
            test_files.extend(test_samples)
            
            # 其余作为训练样本
            train_samples = [s for s in samples if s not in test_samples]
            train_files.extend(train_samples)
        else:
            # 如果样本不足，全部放入训练集
            train_files.extend(samples)
    
    return train_files, test_files

def save_split_result(train_files, test_files, output_dir='./'):
    """保存划分结果到文件"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存训练集文件列表
    with open(os.path.join(output_dir, 'train_files.txt'), 'w') as f:
        for file in sorted(train_files):
            f.write(file + '\n')
    
    # 保存测试集文件列表
    with open(os.path.join(output_dir, 'test_files.txt'), 'w') as f:
        for file in sorted(test_files):
            f.write(file + '\n')
    
    print(f"训练集大小: {len(train_files)}")
    print(f"测试集大小: {len(test_files)}")
    print(f"划分比例: {len(train_files)/len(test_files):.2f}:1")
    
    # 验证测试集中每个任务的样本数
    task_counts = defaultdict(int)
    data_path = '/root/yusun/codes/world_model/libero/data_libero'
    
    for file in test_files:
        pkl = os.path.join(data_path, file, 'episode_info.pkl')
        task = pd.read_pickle(pkl).loc[0, 'task']
        task_counts[task] += 1
    
    print("\n测试集中各任务样本数统计:")
    for task, count in sorted(task_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"{task}: {count}条")
    
    print(f"\n测试集中任务数: {len(task_counts)}")

if __name__ == "__main__":
    data_path = '/root/yusun/codes/world_model/libero/data_libero'
    
    # 划分训练集和测试集，每个任务测试集包含4条
    train_files, test_files = split_train_test(data_path, test_samples_per_task=4)
    
    # 保存划分结果
    save_split_result(train_files, test_files, output_dir='/root/yusun/codes/world_model/libero')
    
    print("\n=== 划分完成 ===")