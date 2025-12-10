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
output_dir = "./deberta-v3-task1"

# Task 1 标签映射 (文字 -> 数字)
label2id = {"Clear Reply": 0, "Ambivalent": 1, "Clear Non-Reply": 2}
id2label = {0: "Clear Reply", 1: "Ambivalent", 2: "Clear Non-Reply"}

# 2. 加载数据
print("🔄 正在加载数据...")
dataset = load_dataset("ailsntua/QEvasion")

# 3. 数据预处理
tokenizer = AutoTokenizer.from_pretrained(model_id)

def preprocess_function(examples):
    # 输入：Question + Answer
    # DeBERTa 会自动把它们拼在一起：[CLS] Question [SEP] Answer [SEP]
    inputs = tokenizer(
        examples["interview_question"], 
        examples["interview_answer"], 
        truncation=True, 
        max_length=512  # Encoder 模型通常限制 512，足够了
    )
    
    # 处理标签
    labels = []
    for label in examples["clarity_label"]:
        # 清洗标签名字
        if label == "Ambiguous": label = "Ambivalent"
        if not label: label = "Ambivalent" # 兜底
        labels.append(label2id.get(label, 1)) # 默认 Ambivalent
    
    inputs["labels"] = labels
    return inputs

print("🛠️ 正在格式化数据 (DeBERTa 格式)...")
encoded_dataset = dataset.map(preprocess_function, batched=True)

# 4. 加载模型 (SequenceClassification)
print(f"🚀 正在加载 {model_id}...")
model = AutoModelForSequenceClassification.from_pretrained(
    model_id,
    num_labels=3,
    id2label=id2label,
    label2id=label2id
)

# 5. 定义评估指标
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return {
        "f1": f1_score(labels, predictions, average="macro")
    }

# 6. 训练参数
training_args = TrainingArguments(
    output_dir=output_dir,
    learning_rate=2e-5,          # Encoder 模型 LR 要小
    per_device_train_batch_size=8, # A800 随便跑
    per_device_eval_batch_size=16,
    num_train_epochs=5,          # 多跑几轮，因为它收敛快
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    report_to="none",
    fp16=True  # DeBERTa 建议用 fp16
)

# 7. 开始训练
print("🔥 开始训练 DeBERTa...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_dataset["train"],
    eval_dataset=encoded_dataset["test"].select(range(50)), # 简单验证一下
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)

trainer.train()

# 保存
trainer.save_model(output_dir)
print(f"✅ DeBERTa 训练完成！保存至 {output_dir}")