import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import classification_report, f1_score
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    AutoModelForSequenceClassification,
    BitsAndBytesConfig
)
from peft import PeftModel
import gc
import torch.nn.functional as F

# ==========================================
# 1. 基础配置
# ==========================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
base_model_id = "Qwen/Qwen2.5-7B-Instruct"

# 🔥 模型路径
path_qwen_task2 = "./final_model_qwen"
path_deberta_task1 = "./deberta-v3-task1-weighted" # 加权版

# ==========================================
# 2. 推理部分 (保持不变，快速略过)
# ==========================================
# ... (省略重复的加载函数，直接复用你之前的逻辑) ...
# 为了代码简洁，我假设你已经跑过推理，或者这里重新写一下最简推理逻辑

def get_deberta_preds(df):
    print("🚀 加载 DeBERTa...")
    tokenizer = AutoTokenizer.from_pretrained(path_deberta_task1)
    model = AutoModelForSequenceClassification.from_pretrained(path_deberta_task1)
    model.eval().to("cuda")
    
    preds = []
    print("⚡ DeBERTa 推理...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        inputs = tokenizer(row["interview_question"], row["interview_answer"], return_tensors="pt", truncation=True, max_length=512).to("cuda")
        with torch.no_grad():
            outputs = model(**inputs)
            # 直接拿预测 ID
            pred_id = torch.argmax(outputs.logits, dim=-1).item()
            preds.append(pred_id) # 0, 1, 2
    
    del model
    torch.cuda.empty_cache()
    return np.array(preds)

def get_qwen_preds(df):
    print("🚀 加载 Qwen...")
    bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, quantization_config=bnb_config, device_map="auto", attn_implementation="flash_attention_2", trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    tokenizer.pad_token = tokenizer.eos_token
    model = PeftModel.from_pretrained(base_model, path_qwen_task2).eval()
    
    preds = []
    task2_options = "Explicit, Implicit, Dodging, General, Deflection, Partial, Declining, Ignorance, Clarification"
    print("⚡ Qwen 推理...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        prompt = f"<|im_start|>system\nClassify the evasion strategy into: {task2_options}. Output ONLY the category.<|im_end|>\n<|im_start|>user\n### Question:\n{row['interview_question']}\n\n### Answer:\n{row['interview_answer']}<|im_end|>\n<|im_start|>assistant\n"
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=20, do_sample=False)
        text = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True).strip()
        
        # 映射 Task2 -> Task1 ID
        # 0: Clear Reply, 1: Ambivalent, 2: Clear Non-Reply
        if "Explicit" in text: res = 0
        elif any(x in text for x in ["Declining", "ignorance", "Clarification"]): res = 2
        else: res = 1
        preds.append(res)
        
    del model
    torch.cuda.empty_cache()
    return np.array(preds)

# ==========================================
# 3. 主程序：逻辑融合
# ==========================================
print("🔄 加载数据...")
dataset = load_dataset("ailsntua/QEvasion")
test_df = dataset['test'].to_pandas().dropna(subset=['clarity_label'])

# ID 映射: 0=Clear Reply, 1=Ambivalent, 2=Clear Non-Reply
label2id = {"Clear Reply": 0, "Ambivalent": 1, "Clear Non-Reply": 2, "Ambiguous": 1}
y_true = [label2id.get(x, 1) for x in test_df['clarity_label']]

# 获取预测 (如果你之前跑过，可以直接读取 csv，这里为了完整性重跑)
deb_ids = get_deberta_preds(test_df)
qwen_ids = get_qwen_preds(test_df)

print("\n⚗️ 正在执行 [逻辑过滤策略]...")
final_preds_id = []

# 核心策略：
# DeBERTa (加权) 非常容易把 Ambivalent 误判为 Non-Reply (2)。
# 规则：当 DeBERTa 选 2，而 Qwen 选 1 时 -> 信 Qwen，改回 1。
# 规则：其他情况，信 DeBERTa。

change_count = 0
for i in range(len(test_df)):
    d = deb_ids[i]
    q = qwen_ids[i]
    
    final = d # 默认信 DeBERTa
    
    # 🔥 修正逻辑
    if d == 2 and q == 1:
        final = 1 # 修正回 Ambivalent
        change_count += 1
    
    # 🔥 也可以试试修正 Clear Reply
    # 如果 DeBERTa 觉得是 Ambivalent(1)，但 Qwen 觉得是 Clear Reply(0)
    # 因为 DeBERTa 有时候对 Clear Reply 召回率低
    if d == 1 and q == 0:
        final = 0
        change_count += 1
        
    final_preds_id.append(final)

print(f"🔄 共触发修正 {change_count} 次")

# 还原文字标签
id2label = {0: "Clear Reply", 1: "Ambivalent", 2: "Clear Non-Reply"}
final_preds_str = [id2label[i] for i in final_preds_id]
y_true_str = [id2label[i] for i in y_true]

# ==========================================
# 4. 算分
# ==========================================
print("\n" + "="*60)
print("🏆 逻辑融合成绩单 (Logic Fusion)")
print("="*60)

f1 = f1_score(y_true_str, final_preds_str, average='macro', zero_division=0)
print(f"🏆 Macro F1 Score: {f1:.4f}")
print("-" * 50)
print(classification_report(y_true_str, final_preds_str, zero_division=0))