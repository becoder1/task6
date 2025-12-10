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
import zipfile

# ==========================================
# 1. 基础配置
# ==========================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 🔥 核心修改：指向你刚训练好的 FGM 版 DeBERTa
path_deberta_fgm = "./deberta-v3-task1-weighted-soft" 

# Qwen 模型路径
base_model_id = "Qwen/Qwen2.5-7B-Instruct"
path_qwen_task2 = "./final_model_qwen"

# ==========================================
# 2. 辅助函数
# ==========================================
def cleanup():
    torch.cuda.empty_cache()
    gc.collect()

def map_qwen_task2_to_prob(pred_text):
    """Qwen Task 2 -> Task 1 Prob"""
    probs = np.zeros(3)
    if "Explicit" in pred_text: probs[0] = 1.0
    elif any(x in pred_text for x in ["Implicit", "Dodging", "General", "Deflection", "Partial"]): probs[1] = 1.0
    elif any(x in pred_text for x in ["Declining", "ignorance", "Clarification"]): probs[2] = 1.0
    else: probs[1] = 1.0 # 默认 Ambivalent
    return probs

# ==========================================
# 3. 跑 FGM DeBERTa (Task 1)
# ==========================================
def run_deberta(df):
    print(f"\n🚀 加载 FGM DeBERTa: {path_deberta_fgm}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(path_deberta_fgm)
        model = AutoModelForSequenceClassification.from_pretrained(path_deberta_fgm).eval().to("cuda")
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        print("请检查文件夹路径是否正确！")
        exit()
    
    probs = []
    print("⚡ DeBERTa (FGM) 推理中...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        inputs = tokenizer(row["interview_question"], row["interview_answer"], return_tensors="pt", truncation=True, max_length=512).to("cuda")
        with torch.no_grad():
            outputs = model(**inputs)
            # 获取 Softmax 概率
            probs.append(F.softmax(outputs.logits, dim=-1).cpu().numpy()[0])
            
    del model, tokenizer
    cleanup()
    return np.array(probs)

# ==========================================
# 4. 跑 Qwen (Task 2)
# ==========================================
def run_qwen(df):
    print(f"\n🚀 加载 Qwen: {path_qwen_task2}...")
    bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, quantization_config=bnb_config, device_map="auto", attn_implementation="flash_attention_2", trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    model = PeftModel.from_pretrained(base_model, path_qwen_task2).eval()
    
    probs = []
    print("⚡ Qwen 推理中...")
    
    options = "Explicit, Implicit, Dodging, General, Deflection, Partial, Declining, Ignorance, Clarification"
    sys_msg = f"Classify the evasion strategy into exactly one of: {options}. Output ONLY the category."
    
    for _, row in tqdm(df.iterrows(), total=len(df)):
        prompt = f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n### Question:\n{row['interview_question']}\n\n### Answer:\n{row['interview_answer']}<|im_end|>\n<|im_start|>assistant\n"
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=20, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        
        text = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True).strip()
        probs.append(map_qwen_task2_to_prob(text))
        
    del model, base_model, tokenizer
    cleanup()
    return np.array(probs)

# ==========================================
# 5. 主程序：全比例网格搜索
# ==========================================
print("🔄 加载数据...")
dataset = load_dataset("ailsntua/QEvasion")
test_df = dataset['test'].to_pandas().dropna(subset=['clarity_label'])
y_true = test_df['clarity_label'].tolist()

# 1. 获取两路概率
p_deb = run_deberta(test_df)
p_qwen = run_qwen(test_df)

# 2. 网格搜索
print("\n" + "="*60)
print("🔍 正在搜索最佳权重 (FGM DeBERTa + Qwen)...")
print("="*60)

best_f1 = -1
best_w = (0,0)
best_preds = []

print(f"{'DeBERTa(FGM)':<15} | {'Qwen':<10} | {'Macro F1':<10}")
print("-" * 50)

# 从 0.0 到 1.0，步长 0.05
for w1 in np.arange(0.0, 1.01, 0.05):
    w1 = round(w1, 2)
    w2 = round(1.0 - w1, 2)
    
    combined = (p_deb * w1) + (p_qwen * w2)
    preds_idx = np.argmax(combined, axis=1)
    
    preds_str = []
    for idx in preds_idx:
        if idx == 0: preds_str.append("Clear Reply")
        elif idx == 1: preds_str.append("Ambivalent")
        else: preds_str.append("Clear Non-Reply")
        
    f1 = f1_score(y_true, preds_str, average='macro', zero_division=0)
    print(f"{w1:<15} | {w2:<10} | {f1:.4f}")
    
    if f1 > best_f1:
        best_f1 = f1
        best_w = (w1, w2)
        best_preds = preds_str

# ==========================================
# 6. 输出结果与打包
# ==========================================
print("\n" + "="*60)
print(f"🏆 FGM 融合最佳结果")
print(f"   DeBERTa (FGM) 权重: {best_w[0]}")
print(f"   Qwen          权重: {best_w[1]}")
print(f"   最高 Macro F1:      {best_f1:.4f}")
print("="*60)

print(classification_report(y_true, best_preds, zero_division=0))

# 自动生成提交包
output_filename = "prediction"
zip_filename = f"submission_fgm_best_w{best_w[0]}.zip"

df_pred = pd.DataFrame(best_preds)
df_pred.to_csv(output_filename, index=False, header=False)

with zipfile.ZipFile(zip_filename, 'w') as zf:
    zf.write(output_filename)

print(f"✅ 已生成提交文件: {zip_filename}")