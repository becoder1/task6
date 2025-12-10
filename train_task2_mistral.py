import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig, 
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# ==========================================
# 1. 基础配置
# ==========================================
# 如果你在国内，请保留这行；如果在海外，请注释掉
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

model_id = "mistralai/Mistral-7B-Instruct-v0.3" 
output_dir = "./mistral-v0.3-task2"

# ==========================================
# 2. 数据处理 (Task 2: 9分类)
# ==========================================
print("🔄 正在加载数据...")
dataset = load_dataset("ailsntua/QEvasion")

# 9个标准类别
STANDARD_LABELS = [
    "Explicit", "Implicit", "Dodging", "General", "Deflection", 
    "Partial", "Declining", "Ignorance", "Clarification"
]
# 清洗映射 (防止数据集标签不统一)
LABEL_ALIAS = {
    "Partial/half-answer": "Partial",
    "Declining to answer": "Declining",
    "Claims ignorance": "Ignorance",
    "Ambiguous": "Implicit"
}

def format_mistral_prompt(row):
    q = row['interview_question']
    a = row['interview_answer']
    raw_label = row['evasion_label']
    
    label = raw_label
    if raw_label in LABEL_ALIAS: label = LABEL_ALIAS[raw_label]
    if label not in STANDARD_LABELS: return None 

    # 🔥 Mistral 标准 Prompt 格式
    # <s>[INST] Instruction... [/INST] Output</s>
    sys_msg = f"Classify the evasion strategy into exactly one of: {', '.join(STANDARD_LABELS)}."
    
    prompt = (
        f"<s>[INST] {sys_msg}\n\n"
        f"### Question:\n{q}\n\n### Answer:\n{a} [/INST] "
        f"{label}</s>"
    )
    return prompt

print("🛠️ 正在格式化 Mistral 数据...")
dataset = dataset.filter(lambda x: x['evasion_label'] is not None)
dataset = dataset.map(lambda x: {"text": format_mistral_prompt(x)})
dataset = dataset.filter(lambda x: x["text"] is not None)

# ==========================================
# 3. 加载模型
# ==========================================
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
)

print(f"🚀 正在加载 {model_id}...")
model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    quantization_config=bnb_config, 
    device_map="auto", 
    attn_implementation="flash_attention_2", 
    use_cache=False
)
tokenizer = AutoTokenizer.from_pretrained(model_id)

# 🔥 Mistral 特殊处理：PAD Token
# Mistral v0.3 默认没有 pad_token，通常设为 unk_token
tokenizer.pad_token = tokenizer.unk_token
tokenizer.padding_side = "right" # 训练时必须 Right Padding
model.config.pad_token_id = tokenizer.pad_token_id

# ==========================================
# 4. LoRA 配置
# ==========================================
peft_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
)
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, peft_config)

# ==========================================
# 5. 训练
# ==========================================
training_args = TrainingArguments(
    output_dir=output_dir,
    num_train_epochs=3,
    per_device_train_batch_size=4, # A800 显存大，Mistral 可以尝试开大一点
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
    report_to="none",
)

print("🔥 开始训练 Mistral v0.3...")
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset["train"],
    peft_config=peft_config,
    dataset_text_field="text",
    tokenizer=tokenizer,
    args=training_args,
    max_seq_length=1024
)

trainer.train()
trainer.model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)
print(f"✅ Mistral 模型训练完成！保存至 {output_dir}")