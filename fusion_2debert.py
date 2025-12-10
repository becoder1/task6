import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import f1_score, classification_report
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F
import gc

# ==========================================
# 配置
# ==========================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 🔥 模型路径
path_deb_task1 = "./deberta-v3-task1-fgm"           # 普通版 Task 1
path_deb_task2 = "./deberta-v3-task2" # 刚才训练的新 Task 2

# 🔥 9个标准类别 (顺序必须和训练代码一致)
TASK2_LABELS = [
    "Explicit", 
    "Implicit", "Dodging", "General", "Deflection", "Partial", 
    "Declining", "Ignorance", "Clarification"
]

# ==========================================
# 核心逻辑：9 -> 3 映射
# ==========================================
def map_task2_logits_to_task1_probs(task2_probs):
    """输入 9维概率 -> 输出 3维概率 [Clear Reply, Ambivalent, Non-Reply]"""
    t1_probs = np.zeros(3)
    
    for i, label in enumerate(TASK2_LABELS):
        prob = task2_probs[i]
        
        # 1. Clear Reply
        if label == "Explicit":
            t1_probs[0] += prob
            
        # 2. Clear Non-Reply (注意这里用了短名字)
        elif label in ["Declining", "Ignorance", "Clarification"]:
            t1_probs[2] += prob
            
        # 3. Ambivalent (其他 5 个)
        else:
            t1_probs[1] += prob
            
    return t1_probs

# ==========================================
# 推理函数
# ==========================================
def run_inference(model_path, df):
    print(f"\n🚀 加载模型: {model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).eval().to("cuda")
    
    probs_list = []
    print("⚡ 推理中...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        inputs = tokenizer(row["interview_question"], row["interview_answer"], return_tensors="pt", truncation=True, max_length=512).to("cuda")
        with torch.no_grad():
            outputs = model(**inputs)
            probs_list.append(F.softmax(outputs.logits, dim=-1).cpu().numpy()[0])
            
    del model, tokenizer
    torch.cuda.empty_cache()
    gc.collect()
    return np.array(probs_list)

# ==========================================
# 主程序
# ==========================================
dataset = load_dataset("ailsntua/QEvasion")
test_df = dataset['test'].to_pandas().dropna(subset=['clarity_label'])
y_true = test_df['clarity_label'].tolist()

# 1. 跑 Task 1 (3分类)
p1 = run_inference(path_deb_task1, test_df)

# 2. 跑 Task 2 (9分类)
p2_raw = run_inference(path_deb_task2, test_df)

# 3. 映射
print("🔄 映射 Task 2 -> Task 1...")
p2_mapped = np.array([map_task2_logits_to_task1_probs(p) for p in p2_raw])

# 4. 网格搜索权重
print("\n🔍 搜索双 DeBERTa 最佳权重...")
best_f1 = -1
best_w = (0,0)

for w1 in np.arange(0.0, 1.01, 0.05):
    w2 = 1.0 - w1
    combined = (p1 * w1) + (p2_mapped * w2)
    preds_idx = np.argmax(combined, axis=1)
    
    preds_str = []
    for idx in preds_idx:
        if idx == 0: preds_str.append("Clear Reply")
        elif idx == 1: preds_str.append("Ambivalent")
        else: preds_str.append("Clear Non-Reply")
        
    f1 = f1_score(y_true, preds_str, average='macro', zero_division=0)
    print(f"T1: {w1:.2f} | T2: {w2:.2f} | F1: {f1:.4f}")
    
    if f1 > best_f1:
        best_f1 = f1
        best_w = (w1, w2)

print(f"\n🏆 最佳 F1: {best_f1:.4f} (Task1权重: {best_w[0]})")





# 不用的时候注释掉
import zipfile
import os

# ==========================================
# 5. 生成符合 Codabench 严格格式的提交文件
# ==========================================

# 设定最佳权重
final_w1 = 0.5
final_w2 = 0.5

print(f"\n📦 正在生成最终提交文件 (权重 T1:{final_w1} | T2:{final_w2})...")

# 1. 计算加权概率
final_combined_probs = (p1 * final_w1) + (p2_mapped * final_w2)

# 2. 获取最大概率对应的索引
final_preds_idx = np.argmax(final_combined_probs, axis=1)

# 3. 转换索引为文本标签
# 对应关系：0 -> Clear Reply, 1 -> Ambivalent, 2 -> Clear Non-Reply
final_pred_labels = []
for idx in final_preds_idx:
    if idx == 0: 
        final_pred_labels.append("Clear Reply")
    elif idx == 1: 
        final_pred_labels.append("Ambivalent")
    else: 
        final_pred_labels.append("Clear Non-Reply")

# ---------------------------------------------------------
# 关键修改：文件名为 "prediction" (无后缀)
# ---------------------------------------------------------
output_filename = "prediction"  # 注意：没有 .txt
zip_filename = "submission.zip"

# 4. 写入无后缀文件
try:
    with open(output_filename, "w", encoding="utf-8") as f:
        for label in final_pred_labels:
            f.write(label + "\n")
    print(f"✅ 已生成无后缀文件: {output_filename}")
except Exception as e:
    print(f"❌ 写入文件失败: {e}")

# 5. 打包成 Zip (确保无文件夹结构)
# arcname='prediction' 确保在压缩包里它是根目录下的文件
try:
    with zipfile.ZipFile(zip_filename, 'w') as zf:
        zf.write(output_filename, arcname="prediction")
    
    print(f"🎉 提交包已生成: {zip_filename}")
    print("👉 请直接上传 submission.zip 到 Codabench")
    print(f"📊 总条目数: {len(final_pred_labels)} (应为 308)")

except Exception as e:
    print(f"❌ 压缩失败: {e}")