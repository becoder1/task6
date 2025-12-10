import os
import torch
import numpy as np
from datasets import load_dataset
from sklearn.metrics import f1_score
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    DataCollatorWithPadding
)

# 1. 基础配置
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
model_id = "microsoft/deberta-v3-large"
output_dir = "./deberta-v3-task2-9class-fixed"

# 9个标准类别
STANDARD_LABELS = [
    "Explicit", 
    "Implicit", "Dodging", "General", "Deflection", "Partial", 
    "Declining", "Ignorance", "Clarification"
]
label2id = {label: i for i, label in enumerate(STANDARD_LABELS)}
id2label = {i: label for i, label in enumerate(STANDARD_LABELS)}

# 标签清洗字典
LABEL_ALIAS = {
    "Partial/half-answer": "Partial",
    "Declining to answer": "Declining",
    "Claims ignorance": "Ignorance",
    "Ambiguous": "Implicit"
}

# 2. 加载并“体检”数据
print("🔄 正在加载数据...")
dataset = load_dataset("ailsntua/QEvasion")

print("\n===== 🕵️‍♂️ 数据侦探模式 =====")
# 看看原始标签到底长啥样
train_raw_labels = dataset['train']['evasion_label']
unique_labels = set(train_raw_labels)
print(f"原始训练集大小: {len(dataset['train'])}")
print(f"原始标签样本 (前10个): {train_raw_labels[:10]}")
print(f"原始标签去重后数量: {len(unique_labels)}")
print(f"部分去重标签: {list(unique_labels)[:5]}...")

# 定义更稳健的清洗函数
def clean_label(raw_label):
    if not isinstance(raw_label, str): return None
    raw_label = raw_label.strip()
    
    # 精确匹配
    if raw_label in LABEL_ALIAS: return LABEL_ALIAS[raw_label]
    if raw_label in STANDARD_LABELS: return raw_label
    
    # 模糊匹配 (忽略大小写)
    for std in STANDARD_LABELS:
        if std.lower() == raw_label.lower(): return std
        if std.lower() in raw_label.lower(): return std # 包含匹配
        
    return None

# 测试过滤效果
valid_count = sum(1 for x in train_raw_labels if clean_label(x) is not None)
print(f"🔍 经过清洗后，预计剩余有效数据: {valid_count} 条")

if valid_count == 0:
    print("❌ 错误：清洗逻辑会导致所有数据被过滤！请检查 LABEL_ALIAS 和 STANDARD_LABELS 是否覆盖了原始标签。")
    print("程序停止。")
    exit()

# 3. 预处理
tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)

def preprocess_function(examples):
    # 文本编码
    tokenized = tokenizer(
        examples["interview_question"], 
        examples["interview_answer"], 
        truncation=True, 
        max_length=512
    )
    
    # 标签编码
    labels = []
    for raw in examples["evasion_label"]:
        cleaned = clean_label(raw)
        # 如果清洗失败，给一个默认值 (Implicit)，防止报错
        # (因为我们之前已经 filter 过了，理论上这步不会遇到 None，为了保险起见)
        if cleaned:
            labels.append(label2id[cleaned])
        else:
            labels.append(1) # Default to Implicit
            
    tokenized["labels"] = labels
    return tokenized

def filter_valid(x):
    return clean_label(x["evasion_label"]) is not None

print("\n🛠️ 正在过滤和格式化...")
# 先过滤
train_ds = dataset["train"].filter(filter_valid)
# 验证集 (Test集如果没有evasion_label会变空，这没关系，只要训练集有就行)
val_ds = dataset["test"].filter(filter_valid)
if len(val_ds) > 50: val_ds = val_ds.select(range(50))

print(f"✅ 最终投入训练集大小: {len(train_ds)}")

# 格式化并移除旧列
encoded_train = train_ds.map(
    preprocess_function, 
    batched=True,
    remove_columns=train_ds.column_names # 移除原始列
)
encoded_val = val_ds.map(
    preprocess_function, 
    batched=True,
    remove_columns=val_ds.column_names
)

# 再次检查列名 (Debug)
print(f"📊 最终数据集列名: {encoded_train.column_names}")
# 确保包含 'input_ids', 'attention_mask', 'labels'

# 4. 训练
model = AutoModelForSequenceClassification.from_pretrained(
    model_id,
    num_labels=len(STANDARD_LABELS),
    id2label=id2label,
    label2id=label2id
)

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return {"f1": f1_score(labels, predictions, average="macro")}

training_args = TrainingArguments(
    output_dir=output_dir,
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    num_train_epochs=5,
    weight_decay=0.01,
    eval_strategy="epoch" if len(val_ds) > 0 else "no", # 如果验证集为空就不验证
    save_strategy="epoch",
    load_best_model_at_end=True if len(val_ds) > 0 else False,
    metric_for_best_model="f1",
    report_to="none",
    fp16=True
)

print("\n🔥 开始训练...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_train,
    eval_dataset=encoded_val if len(val_ds) > 0 else None,
    processing_class=tokenizer, # 使用 processing_class 替代 tokenizer 参数 (新版 HF)
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)

trainer.train()
trainer.save_model(output_dir)
print(f"✅ 训练完成！保存至 {output_dir}")