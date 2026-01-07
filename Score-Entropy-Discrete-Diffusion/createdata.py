# create_test_data.py
import json

# 创建训练数据
train_data = [
    {
        "instruction": "请介绍一下机器学习",
        "input": "",
        "output": "机器学习是人工智能的一个分支，它使计算机能够从数据中学习模式，而无需明确编程。"
    },
    {
        "instruction": "什么是Python",
        "input": "",
        "output": "Python是一种高级编程语言，以简洁易读著称，广泛用于数据科学、Web开发和人工智能领域。"
    },
    {
        "instruction": "翻译成英文",
        "input": "今天天气很好",
        "output": "The weather is very nice today."
    }
]

# 扩充到100条（测试用）
train_data = train_data * 34  # 约100条

# 验证数据
valid_data = [
    {
        "instruction": "解释深度学习",
        "input": "",
        "output": "深度学习是机器学习的子集，使用多层神经网络来学习数据的复杂表示。"
    }
] * 10  # 10条验证数据

# 保存
with open('data/sft_train.json', 'w', encoding='utf-8') as f:
    json.dump(train_data, f, ensure_ascii=False, indent=2)

with open('data/sft_valid.json', 'w', encoding='utf-8') as f:
    json.dump(valid_data, f, ensure_ascii=False, indent=2)

print(f"训练数据: {len(train_data)} 条")
print(f"验证数据: {len(valid_data)} 条")
print("数据已保存到 data/ 目录")
