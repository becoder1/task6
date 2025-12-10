import os
import torch
from torch import nn
from transformers import Trainer, TrainingArguments, AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding
from datasets import load_dataset
import numpy as np
from sklearn.metrics import f1_score

# ==========================================
# 1. FGM 对抗训练工具类 (核心)
# ==========================================
class FGM:
    def __init__(self, model):
        self.model = model
        self.backup = {}

    def attack(self, epsilon=1.0, emb_name='word_embeddings'):
        #在这个 Embedding 上加噪声
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and not torch.isnan(norm):
                    r_at = epsilon * param.grad / norm
                    param.data.add_(r_at)

    def restore(self, emb_name='word_embeddings'):
        # 恢复原始 Embedding
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}

# ==========================================
# 2. 自定义 Trainer (集成 FGM)
# ==========================================
class FGMTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fgm = FGM(self.model)

    # 🔥 修改点：增加 num_items_in_batch=None 参数
    def training_step(self, model, inputs, num_items_in_batch=None):
        model.train()
        inputs = self._prepare_inputs(inputs)
        
        # 1. 正常计算 Loss
        # 注意：这里调用 compute_loss 时，如果你的 transformers 版本很新，
        # 它可能也需要传 num_items_in_batch，但通常 compute_loss 会自动处理 kwargs
        # 为了保险，我们只传 model 和 inputs，这是最通用的
        loss = self.compute_loss(model, inputs)
        
        # 2. 反向传播 (得到梯度)
        if self.args.n_gpu > 1:
            loss = loss.mean()
        
        # 处理梯度缩放 (Mixed Precision / fp16)
        if self.accelerator is not None:
             self.accelerator.backward(loss)
        else:
             loss.backward()
        
        # 3. 🔥 FGM 对抗攻击 🔥
        # 加噪声 -> 再算一次 Loss -> 累加梯度
        self.fgm.attack(epsilon=0.6) 
        
        loss_adv = self.compute_loss(model, inputs)
        if self.args.n_gpu > 1:
            loss_adv = loss_adv.mean()
        
        if self.accelerator is not None:
             self.accelerator.backward(loss_adv)
        else:
             loss_adv.backward()
        
        # 4. 恢复原始参数
        self.fgm.restore()
        
        # 返回 loss.detach() 以节省显存
        return loss.detach()

# ==========================================
# 3. 基础配置与数据加载 (复用之前的)
# ==========================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
model_id = "microsoft/deberta-v3-large"
output_dir = "./deberta-v3-task1-fgm"

label2id = {"Clear Reply": 0, "Ambivalent": 1, "Clear Non-Reply": 2}
id2label = {0: "Clear Reply", 1: "Ambivalent", 2: "Clear Non-Reply"}

print("🔄 加载数据...")
dataset = load_dataset("ailsntua/QEvasion")
tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)

def preprocess_function(examples):
    inputs = tokenizer(examples["interview_question"], examples["interview_answer"], truncation=True, max_length=512)
    labels = []
    for label in examples["clarity_label"]:
        labels.append(label2id.get(label, 1)) # Default Ambivalent
    inputs["labels"] = labels
    return inputs

encoded_dataset = dataset.map(preprocess_function, batched=True, remove_columns=dataset['train'].column_names)

# ==========================================
# 4. 训练
# ==========================================
model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=3, id2label=id2label, label2id=label2id)

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return {"f1": f1_score(labels, predictions, average="macro")}

training_args = TrainingArguments(
    output_dir=output_dir,
    learning_rate=1e-5, # FGM 训练时 LR 不宜过大
    per_device_train_batch_size=4, # FGM 显存占用会变大，BatchSize 可能要减半
    gradient_accumulation_steps=2, #以此找回 BatchSize
    num_train_epochs=4,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    fp16=True,
    report_to="none"
)

# 使用自定义的 FGMTrainer
trainer = FGMTrainer(
    model=model,
    args=training_args,
    train_dataset=encoded_dataset["train"],
    eval_dataset=encoded_dataset["test"].select(range(50)),
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)

print("🔥 开始对抗训练 (FGM)...")
trainer.train()
trainer.save_model(output_dir)
print("✅ FGM 训练完成！")