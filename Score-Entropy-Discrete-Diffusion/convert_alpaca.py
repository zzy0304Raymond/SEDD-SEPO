"""
将 Alpaca parquet 转换为 JSON，保持原始字段名
"""

import pandas as pd
import json
import os
import random

def convert_alpaca(parquet_path, output_dir='data', train_ratio=0.95):
    # 读取 parquet
    print(f"Reading {parquet_path}...")
    df = pd.read_parquet(parquet_path)
    print(f"Total samples: {len(df)}")
    
    # 转换为字典列表，保持原始字段
    data = []
    for idx, row in df.iterrows():
        sample = {
            "instruction": str(row.get('instruction', '')),
            "input": str(row.get('input', '')) if pd.notna(row.get('input', '')) else '',
            "output": str(row.get('output', ''))
        }
        data.append(sample)
    
    print(f"Converted {len(data)} samples")
    
    # 打乱
    random.seed(42)
    random.shuffle(data)
    
    # 分割
    split_idx = int(len(data) * train_ratio)
    train_data = data[:split_idx]
    valid_data = data[split_idx:]
    
    print(f"Train: {len(train_data)}, Valid: {len(valid_data)}")
    
    # 保存
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(output_dir, 'sft_train.json'), 'w') as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)
    
    with open(os.path.join(output_dir, 'sft_valid.json'), 'w') as f:
        json.dump(valid_data, f, indent=2, ensure_ascii=False)
    
    print("Done!")
    print(f"\nSample:\n{json.dumps(train_data[0], indent=2)}")

if __name__ == "__main__":
    convert_alpaca('alpaca.parquet')
