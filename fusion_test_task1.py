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

# 🔥 模型路径 (请确认路径正确)
path_qwen_task2 = "./final_model_qwen"      # 训练好的 Qwen (Task 2)
path_deberta_task1 = "./deberta-v3-task1"   # 正在训练的 DeBERTa (Task 1)

# ⚖️ 融合权重 (核心玄学)
# DeBERTa 是分类专家，权重给高点；Qwen 提供辅助
WEIGHT_DEBERTA = 0.6
WEIGHT_QWEN = 0.4

# Task 1 的目标 3 类 (对应索引 0, 1, 2)
# DeBERTa 的 id2label 是: {0: "Clear Reply", 1: "Ambivalent", 2: "Clear Non-Reply"}
# 我们统一使用这个顺序
TARGET_CLASSES = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
# 映射 DeBERTa 的输出 ID 到我们的统一索引 (假设 DeBERTa 训练时顺序也是这样)
# 如果 DeBERTa 训练时的 label2id 是 {Clear Reply:0, ...}，则不用动

# ==========================================
# 2. 辅助函数
# ==========================================
def cleanup():
    torch.cuda.empty_cache()
    gc.collect()

def map_qwen_task2_to_prob(pred_text):
    """把 Qwen 预测的 Task 2 标签转为 Task 1 的概率向量 [Clear Reply, Ambivalent, Non-Reply]"""
    probs = np.zeros(3)
    
    # 1. Clear Reply (Index 0)
    if "Explicit" in pred_text:
        probs[0] = 1.0
        
    # 2. Ambivalent (Index 1) - 包含大部分
    elif any(x in pred_text for x in ["Implicit", "Dodging", "General", "Deflection", "Partial"]):
        probs[1] = 1.0
        
    # 3. Clear Non-Reply (Index 2)
    elif any(x in pred_text for x in ["Declining", "ignorance", "Clarification"]):
        probs[2] = 1.0
        
    # 兜底：默认 Ambivalent
    else:
        probs[1] = 1.0
    return probs

# ==========================================
# 3. 推理阶段 A: DeBERTa (Task 1 主攻)
# ==========================================
def run_deberta_inference(df):
    print(f"\n🚀 [阶段 1/2] 加载 DeBERTa: {path_deberta_task1}...")
    tokenizer = AutoTokenizer.from_pretrained(path_deberta_task1)
    model = AutoModelForSequenceClassification.from_pretrained(path_deberta_task1)
    model.eval()
    model.to("cuda")
    
    probs_list = []
    print("⚡ DeBERTa 开始推理...")
    
    for _, row in tqdm(df.iterrows(), total=len(df)):
        inputs = tokenizer(
            row["interview_question"], 
            row["interview_answer"], 
            return_tensors="pt", 
            truncation=True, 
            max_length=512
        ).to("cuda")
        
        with torch.no_grad():
            outputs = model(**inputs)
            # 获取 Softmax 概率
            probs = F.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
            # DeBERTa 输出顺序通常依赖 label2id。
            # 假设训练时: 0=Clear Reply, 1=Ambivalent, 2=Clear Non-Reply
            # 如果你的 DeBERTa 训练代码里 label2id 顺序不同，这里需要调整索引映射！
            probs_list.append(probs)
            
    cleanup()
    return np.array(probs_list)

# ==========================================
# 4. 推理阶段 B: Qwen (Task 2 辅助)
# ==========================================
def run_qwen_inference(df):
    print(f"\n🚀 [阶段 2/2] 加载 Qwen (Task 2): {path_qwen_task2}...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id, quantization_config=bnb_config, device_map="auto", attn_implementation="flash_attention_2", trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    tokenizer.pad_token = tokenizer.eos_token
    model = PeftModel.from_pretrained(base_model, path_qwen_task2)
    model.eval()
    
    task2_options = "Explicit, Implicit, Dodging, General, Deflection, Partial, Declining, Ignorance, Clarification"
    sys_msg = f"Classify the evasion strategy into exactly one of: {task2_options}. Output ONLY the category."
    
    probs_list = []
    print("⚡ Qwen 开始推理...")
    
    for _, row in tqdm(df.iterrows(), total=len(df)):
        prompt = f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n### Question:\n{row['interview_question']}\n\n### Answer:\n{row['interview_answer']}<|im_end|>\n<|im_start|>assistant\n"
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=20, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        
        pred_text = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True).strip()
        
        # 映射 text -> 3分类概率 (One-hot模拟)
        # [P_ClearReply, P_Ambivalent, P_NonReply]
        prob_vec = map_qwen_task2_to_prob(pred_text)
        probs_list.append(prob_vec)
        
    cleanup()
    return np.array(probs_list)

# ==========================================
# 5. 主程序
# ==========================================
# 加载数据
print("🔄 正在加载测试数据...")
dataset = load_dataset("ailsntua/QEvasion")
test_df = dataset['test'].to_pandas().dropna(subset=['clarity_label'])
y_true = test_df['clarity_label'].tolist()

# 1. 跑 DeBERTa
probs_deberta = run_deberta_inference(test_df)

# 2. 跑 Qwen
probs_qwen = run_qwen_inference(test_df)

# 3. 融合 (Ensemble)
print("\n⚗️ 正在进行加权融合 (Fusion)...")
final_preds = []

# DeBERTa ID 映射检查:
# 我们假设 DeBERTa 的 ID 0=Clear Reply, 1=Ambivalent, 2=Clear Non-Reply
# Qwen 的 map 函数也是按这个顺序返回的 [P_Clear, P_Amb, P_Non]
# 所以直接相加即可

for i in range(len(test_df)):
    # 核心公式
    combined_prob = (probs_deberta[i] * WEIGHT_DEBERTA) + (probs_qwen[i] * WEIGHT_QWEN)
    
    # 取最大值
    best_idx = np.argmax(combined_prob)
    
    # 映射回标签文本
    # 0 -> Clear Reply, 1 -> Ambivalent, 2 -> Clear Non-Reply
    if best_idx == 0: label = "Clear Reply"
    elif best_idx == 1: label = "Ambivalent"
    else: label = "Clear Non-Reply"
    
    final_preds.append(label)

# 4. 算分
print("\n" + "="*60)
print("🏆 异构模型融合最终成绩单 (Heterogeneous Fusion)")
print(f"   DeBERTa (Task 1) 权重: {WEIGHT_DEBERTA}")
print(f"   Qwen (Task 2)    权重: {WEIGHT_QWEN}")
print("="*60)

f1 = f1_score(y_true, final_preds, average='macro', zero_division=0)
print(f"🏆 Macro F1 Score: {f1:.4f}")
print("-" * 50)
print(classification_report(y_true, final_preds, zero_division=0))

# 保存
test_df['pred_fusion'] = final_preds
test_df.to_csv("hetero_fusion_submission.csv", index=False)
print("✅ 融合完毕！结果已保存。")