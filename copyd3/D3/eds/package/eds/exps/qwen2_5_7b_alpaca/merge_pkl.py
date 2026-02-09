import pandas as pd
from utils.pklreader import PKLReader
import os
import argparse

def merge_pkl_files(input_files, output_file):
    """
    合并多个具有相同结构的pkl文件，生成新的连续ID索引
    
    参数：
    input_files (list): 输入pkl文件路径列表
    output_file (str): 输出pkl文件路径
    
    返回：
    None (结果保存到指定输出文件)
    """
    # 读取所有文件并存储到列表中
    df_list = []
    for file in input_files:
        if not os.path.exists(file):
            raise FileNotFoundError(f"文件不存在: {file}")
        
        df = PKLReader.read(file)
        
        # 确保DataFrame有索引且名称为'id'
        if df.index.name != 'id':
            raise ValueError(f"文件 {file} 的索引名称不是'id'")
        
        df_list.append(df)

    # 验证所有DataFrame结构一致性
    if len(df_list) > 1:
        first_columns = df_list[0].columns
        for i, df in enumerate(df_list[1:]):
            if not df.columns.equals(first_columns):
                raise ValueError(f"文件 {input_files[i+1]} 的列不匹配第一个文件的列")

    # 合并DataFrame并重置索引
    merged_df = pd.concat(df_list, ignore_index=False)
    
    # 重置索引（丢弃旧索引，创建新的连续整数索引）
    merged_df.reset_index(drop=True, inplace=True)
    
    # 重命名索引为'id'
    merged_df.index.name = 'id'
    
    # 保存结果
    # merged_df.to_pickle(output_file)
    PKLReader.save(merged_df, output_file)
    print(f"成功合并 {len(input_files)} 个文件，生成 {len(merged_df)} 条记录")
    print(f"结果已保存到: {output_file}")
def args_parser():

    parser = argparse.ArgumentParser(description="Merge multiple pkl files")
    parser.add_argument("--input_file", type=str, default=r'/lamda12/matc/data4090/datasets/D3/Qwen2_5_7B/ds_{}/openthoughts_all_{}_0_warm_base.pkl', help="List of input pkl file paths")
    parser.add_argument("--output_file", type=str, default=r'/lamda12/matc/data4090/datasets/D3/Qwen2_5_7B/ds_{}/openthoughts_all_0_warm_base.pkl', help="Output pkl file path")
    parser.add_argument("--ver", type=int, default=4, help="Version number for the dataset" )
    parser.add_argument("--num", type=int, default=4, help="Split number for the dataset" )
    return parser.parse_args()
# 使用示例
if __name__ == "__main__":
    # 示例文件路径（替换为实际路径）
    args = args_parser()
    input_files = [
        args.input_file.format(args.ver, i) for i in range(1,args.num+1)
    ]
    output_file = args.output_file.format(args.ver)
    
    merge_pkl_files(input_files, output_file)