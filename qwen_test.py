import os
import torch
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import classification_report, f1_score
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# ==========================================
# 1. 基础配置
# ==========================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
model_id = "Qwen/Qwen2.5-7B-Instruct"
adapter_path = "./final_model_qwen"

# ==========================================
# 2. 准备“思维链”教材 (CoT Examples)
# ==========================================
# 我们人工构造 3 个范例，展示 "先分析策略，再下结论" 的过程
# 这告诉模型：你要用你学到的 Task 2 知识来推导 Task 1
cot_examples = [
    {
        "q": "Do you support the new tax bill?",
        "a": "Yes, I believe it is vital for our economy.",
        "analysis": "The politician gives a direct 'Explicit' answer.",
        "label": "Clear Reply"
    },
    {
        "q": "Why did you vote against the proposal?",
        "a": "Let me ask you, why is the media so obsessed with this? The real issue is immigration!",
        "analysis": "The politician is 'Attacking the question' and using 'Deflection'.",
        "label": "Ambivalent"
    },
    {
        "q": "Will you resign?",
        "a": "I cannot comment on that at this moment.",
        "analysis": "The politician is explicitly 'Declining to answer'.",
        "label": "Clear Non-Reply"
    }
]

# ==========================================
# 3. 加载模型
# ==========================================
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
)
print("🚀 正在加载模型...")
base_model = AutoModelForCausalLM.from_pretrained(
    model_id, quantization_config=bnb_config, device_map="auto", attn_implementation="flash_attention_2", trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token
model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()

# ==========================================
# 4. 构建思维链 Prompt
# ==========================================

def build_cot_prompt(target_q, target_a):
    # 1. 定义规则表 (Rule Book)
    # 直接告诉模型：这是考试大纲，必须按这个来！
    rules_text = """
Here are the definitions for the classification hierarchy:
1. Clear Reply: Contains ONLY strategy 'Explicit'.
2. Ambivalent: Contains strategies 'Implicit', 'Dodging', 'General', 'Deflection', 'Partial/half-answer'.
3. Clear Non-Reply: Contains strategies 'Declining to answer', 'Claims ignorance', 'Clarification'.
"""

    # 2. System Prompt 加入规则
    prompt = (
        "<|im_start|>system\n"
        "You are a political expert. Your job is to classify the response clarity based on the specific evasion strategy used.\n"
        f"{rules_text}\n"  # <--- 🔥 关键点：把规则插在这里
        "Step 1: Analyze the text and identify the specific evasion strategy (Task 2).\n"
        "Step 2: Apply the rules above to determine the Clarity Category (Task 1).\n\n"
        "Format your answer exactly as:\n"
        "Analysis: The politician is using [Strategy].\n"
        "Category: [Clarity Label]<|im_end|>\n"
    )
    
    # 3. 插入范例 (保持不变，或者确保范例符合上述规则)
    for ex in cot_examples:
        prompt += (
            f"<|im_start|>user\n### Question:\n{ex['q']}\n\n### Answer:\n{ex['a']}<|im_end|>\n"
            f"<|im_start|>assistant\nAnalysis: {ex['analysis']}\nCategory: {ex['label']}<|im_end|>\n"
        )
    
    # 4. 插入题目
    prompt += (
        f"<|im_start|>user\n### Question:\n{target_q}\n\n### Answer:\n{target_a}<|im_end|>\n"
        f"<|im_start|>assistant\nAnalysis:"
    )
    return prompt



# ==========================================
# 5. 开始评测
# ==========================================
print("⚡ 开始思维链 (CoT) 评测...")
dataset = load_dataset("ailsntua/QEvasion")
test_df = dataset['test'].to_pandas().dropna(subset=['clarity_label'])

y_true = []
y_pred = []

# Task 1 的标准标签
VALID_LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]

for index, row in tqdm(test_df.iterrows(), total=len(test_df)):
    prompt = build_cot_prompt(row['interview_question'], row['interview_answer'])
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=50, # 稍微长一点，让它写分析
            do_sample=False, 
            pad_token_id=tokenizer.eos_token_id
        )
    
    raw_output = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True).strip()
    
    # 解析输出：提取 "Category:" 后面的内容
    # 假设输出是: "Analysis: The politician is Dodging. \nCategory: Ambivalent"
    final_pred = "Ambivalent" # 默认兜底
    
    try:
        # 尝试按换行符分割，找最后一行包含 Category 的
        lines = raw_output.split('\n')
        for line in lines:
            if "Category:" in line:
                pred_text = line.split("Category:")[1].strip()
                # 清洗
                for label in VALID_LABELS:
                    if label.lower() in pred_text.lower():
                        final_pred = label
                        break
    except:
        pass # 如果格式乱了，就用默认值
            
    y_true.append(row['clarity_label'])
    y_pred.append(final_pred)

# ==========================================
# 6. 输出结果
# ==========================================
print("\n" + "="*60)
print("🎓 Task 1 成绩单 - Chain of Thought (思维链)")
print("   (逻辑：先识别 Task 2 策略 -> 再推导 Task 1 清晰度)")
print("="*60)

f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
print(f"🏆 Macro F1 Score: {f1:.4f}")
print("-" * 50)
print(classification_report(y_true, y_pred, zero_division=0))