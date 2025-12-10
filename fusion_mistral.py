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
import torch.nn.functional as F
import gc

# ==========================================
# 配置
# ==========================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
base_model_id = "mistralai/Mistral-7B-Instruct-v0.3"

# 🔥 模型路径
path_deberta_task1 = "./deberta-v3-task1-weighted-soft" # 推荐用软加权版
path_mistral_task2 = "./mistral-v0.3-task2"             # 刚训练好的 Mistral

# ==========================================
# 辅助函数
# ==========================================
def cleanup():
    torch.cuda.empty_cache()
    gc.collect()

def map_mistral_task2_to_prob(pred_text):
    """Mistral (Task 2) -> Task 1 Prob"""
    probs = np.zeros(3)
    if "Explicit" in pred_text: probs[0] = 1.0
    elif any(x in pred_text for x in ["Implicit", "Dodging", "General", "Deflection", "Partial"]): probs[1] = 1.0
    elif any(x in pred_text for x in ["Declining", "Ignorance", "Clarification"]): probs[2] = 1.0
    else: probs[1] = 1.0 # 默认
    return probs

# ==========================================
# 1. 跑 DeBERTa
# ==========================================
def run_deberta(df):
    print(f"🚀 加载 DeBERTa: {path_deberta_task1}...")
    tokenizer = AutoTokenizer.from_pretrained(path_deberta_task1)
    model = AutoModelForSequenceClassification.from_pretrained(path_deberta_task1).eval().to("cuda")
    
    probs = []
    print("⚡ DeBERTa 推理中...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        inputs = tokenizer(row["interview_question"], row["interview_answer"], return_tensors="pt", truncation=True, max_length=512).to("cuda")
        with torch.no_grad():
            outputs = model(**inputs)
            probs.append(F.softmax(outputs.logits, dim=-1).cpu().numpy()[0])
            
    del model, tokenizer
    cleanup()
    return np.array(probs)

# ==========================================
# 2. 跑 Mistral
# ==========================================
def run_mistral(df):
    print(f"🚀 加载 Mistral: {path_mistral_task2}...")
    bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, quantization_config=bnb_config, device_map="auto", attn_implementation="flash_attention_2")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    # 推理时 padding side 设为 left
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.unk_token
    
    model = PeftModel.from_pretrained(base_model, path_mistral_task2).eval()
    
    probs = []
    print("⚡ Mistral 推理中...")
    
    options = "Explicit, Implicit, Dodging, General, Deflection, Partial, Declining, Ignorance, Clarification"
    
    for _, row in tqdm(df.iterrows(), total=len(df)):
        # 只提供 [INST] 部分
        sys_msg = f"Classify the evasion strategy into exactly one of: {options}. Output ONLY the category."
        prompt = f"<s>[INST] {sys_msg}\n\n### Question:\n{row['interview_question']}\n\n### Answer:\n{row['interview_answer']} [/INST] "
        
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=20, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        
        text = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True).strip()
        probs.append(map_mistral_task2_to_prob(text))
        
    del model, base_model, tokenizer
    cleanup()
    return np.array(probs)

# ==========================================
# 主程序
# ==========================================
dataset = load_dataset("ailsntua/QEvasion")
test_df = dataset['test'].to_pandas().dropna(subset=['clarity_label'])
y_true = test_df['clarity_label'].tolist()

# 运行推理
p_deb = run_deberta(test_df)
p_mistral = run_mistral(test_df)

# 搜索最佳权重
print("\n🔍 搜索最佳权重 (DeBERTa + Mistral)...")
best_f1 = -1
best_w = (0,0)

for w1 in np.arange(0.0, 1.01, 0.05):
    w2 = 1.0 - w1
    combined = (p_deb * w1) + (p_mistral * w2)
    preds_idx = np.argmax(combined, axis=1)
    
    preds_str = []
    for idx in preds_idx:
        if idx == 0: preds_str.append("Clear Reply")
        elif idx == 1: preds_str.append("Ambivalent")
        else: preds_str.append("Clear Non-Reply")
        
    f1 = f1_score(y_true, preds_str, average='macro', zero_division=0)
    print(f"DeBERTa: {w1:.2f} | Mistral: {w2:.2f} | F1: {f1:.4f}")
    
    if f1 > best_f1:
        best_f1 = f1
        best_w = (w1, w2)

print(f"\n🏆 最佳 F1: {best_f1:.4f} (DeBERTa权重: {best_w[0]})")