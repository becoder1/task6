import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import classification_report, f1_score
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==========================================
# 1. 基础配置
# ==========================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 🔥 请确保这里指向你训练好的 DeBERTa 路径
# 如果你使用了 Trainer，路径可能是 "./deberta-v3-task1" 或者里面的 "checkpoint-xxx"
model_path = "./deberta-v3-task1-weighted-soft" 

# 标签映射 (必须与训练时完全一致！)
# DeBERTa 输出的是数字 ID (0, 1, 2)，我们需要转回文字
# 假设训练时的顺序是：0: Clear Reply, 1: Ambivalent, 2: Clear Non-Reply
id2label = {0: "Clear Reply", 1: "Ambivalent", 2: "Clear Non-Reply"}
label2id = {"Clear Reply": 0, "Ambivalent": 1, "Clear Non-Reply": 2}

# ==========================================
# 2. 加载数据
# ==========================================
print("🔄 正在加载测试数据...")
dataset = load_dataset("ailsntua/QEvasion")

# 只评测 Task 1 有标签的数据
test_df = dataset['test'].to_pandas().dropna(subset=['clarity_label'])
print(f"📊 有效评测数据量: {len(test_df)} 条")

# ==========================================
# 3. 加载模型与分词器
# ==========================================
print(f"🚀 正在加载 DeBERTa 模型: {model_path}...")
try:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    model.to("cuda") # 放入显卡
    print("✅ 模型加载成功！")
except Exception as e:
    print(f"❌ 模型加载失败！请检查路径是否正确。错误信息:\n{e}")
    exit()

# ==========================================
# 4. 推理函数
# ==========================================
def predict_one(question, answer):
    # DeBERTa 的标准输入格式：[CLS] Question [SEP] Answer [SEP]
    # Tokenizer 会自动处理拼接
    inputs = tokenizer(
        question, 
        answer, 
        return_tensors="pt", 
        truncation=True, 
        max_length=512
    ).to("cuda")
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    # 获取 Logits 中最大值的索引
    logits = outputs.logits
    pred_id = torch.argmax(logits, dim=-1).item()
    
    # 转为标签文字
    return id2label[pred_id]

# ==========================================
# 5. 批量评测
# ==========================================
print("⚡ 开始评测 DeBERTa (Task 1)...")
y_true = []
y_pred = []

# 用于保存详细结果到文件
results = []

for index, row in tqdm(test_df.iterrows(), total=len(test_df)):
    true_label = row['clarity_label']
    
    # 预测
    pred_label = predict_one(row['interview_question'], row['interview_answer'])
    
    y_true.append(true_label)
    y_pred.append(pred_label)
    
    results.append({
        "question": row['interview_question'],
        "answer": row['interview_answer'],
        "true_label": true_label,
        "pred_label": pred_label,
        "is_correct": true_label == pred_label
    })

# ==========================================
# 6. 输出成绩单
# ==========================================
print("\n" + "="*60)
print("🎓 单模型评测结果: DeBERTa-v3-Large (Task 1)")
print("="*60)

# 计算核心指标
f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
print(f"🏆 Macro F1 Score: {f1:.4f}")
print("-" * 50)
print(classification_report(y_true, y_pred, zero_division=0))

# 保存详细结果，方便分析 Bad Case
df_res = pd.DataFrame(results)
df_res.to_csv("eval_deberta_single_result.csv", index=False)
print(f"✅ 详细预测结果已保存至: eval_deberta_single_result.csv")

# 简单分析
acc = df_res['is_correct'].mean()
print(f"\n📊 准确率 (Accuracy): {acc:.2%}")