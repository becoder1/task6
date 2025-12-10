import os
import torch
import numpy as np
from torch import nn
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
# 🔥 改个名字，防止覆盖之前的模型
output_dir = "./deberta-v3-task1-weighted-soft"

# 标签映射
label2id = {"Clear Reply": 0, "Ambivalent": 1, "Clear Non-Reply": 2}
id2label = {0: "Clear Reply", 1: "Ambivalent", 2: "Clear Non-Reply"}

# ==========================================
# 2. 定义【温和】加权 Trainer
# ==========================================
# 索引对应: [0: Clear Reply, 1: Ambivalent, 2: Clear Non-Reply]
# 之前的猛药: [1.94, 1.0, 5.75]
# 现在的温和: [1.50, 1.0, 3.00]
CLASS_WEIGHTS = torch.tensor([1.5, 1.0, 3.0]).to("cuda")

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        
        # 加权损失
        loss_fct = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS)
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        
        return (loss, outputs) if return_outputs else loss

# ==========================================
# 3. 数据处理 (保持不变)
# ==========================================
print("🔄 加载数据...")
dataset = load_dataset("ailsntua/QEvasion")
tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)

def preprocess_function(examples):
    inputs = tokenizer(examples["interview_question"], examples["interview_answer"], truncation=True, max_length=512)
    labels = []
    for label in examples["clarity_label"]:
        if label == "Ambiguous": label = "Ambivalent"
        if not label: label = "Ambivalent"
        labels.append(label2id.get(label, 1))
    inputs["labels"] = labels
    return inputs

print("🛠️ 格式化数据...")
encoded_dataset = dataset.map(preprocess_function, batched=True, remove_columns=dataset['train'].column_names)

# ==========================================
# 4. 训练参数
# ==========================================
model = AutoModelForSequenceClassification.from_pretrained(
    model_id, num_labels=3, id2label=id2label, label2id=label2id
)

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return {"f1": f1_score(labels, predictions, average="macro")}

training_args = TrainingArguments(
    output_dir=output_dir,
    learning_rate=1e-5,          
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    num_train_epochs=5,          
    weight_decay=0.01,
    eval_strategy="epoch",       
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    report_to="none",
    fp16=True
)

print(f"🔥 开始温和加权训练 (Weights: {CLASS_WEIGHTS.tolist()})...")

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=encoded_dataset["train"],
    eval_dataset=encoded_dataset["test"].select(range(50)), 
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)

trainer.train()
trainer.save_model(output_dir)
print(f"✅ 温和加权模型训练完成！保存至 {output_dir}")