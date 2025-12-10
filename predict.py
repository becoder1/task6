import os
import torch
import pandas as pd
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# ==========================================
# 1. 基础配置
# ==========================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
model_id = "Qwen/Qwen2.5-7B-Instruct"
adapter_path = "./final_model_qwen"  # 训练好的模型路径

# ==========================================
# 2. 加载数据 (只读入，不看答案)
# ==========================================
print("🔄 正在加载测试数据...")
dataset = load_dataset("ailsntua/QEvasion")
test_df = dataset['test'].to_pandas()

# 比赛通常要求提交 ID 和 预测结果，我们先确认一下数据里有没有 ID 列
# 如果没有，通常用索引
print(f"📊 待预测数据量: {len(test_df)} 条")

# ==========================================
# 3. 加载模型
# ==========================================
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

print("🚀 正在加载模型...")
base_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    attn_implementation="flash_attention_2", 
    trust_remote_code=True
)

tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

# 加载你的 LoRA
model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()

# ==========================================
# 4. 定义预测函数
# ==========================================
def get_prediction(question, answer):
    system_prompt = "You are a political expert. Analyze the following Question-Answer pair. Classify the politician's response into one of the evasion categories."
    
    # Prompt 必须和训练时完全一致
    prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n### Question:\n{question}\n\n### Answer:\n{answer}<|im_end|>\n<|im_start|>assistant\n"
    
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=50,
            do_sample=False, # 严谨预测，不要随机
            pad_token_id=tokenizer.eos_token_id
        )
    
    # 截取生成的标签
    generated_ids = outputs[0][len(inputs.input_ids[0]):]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return response

# ==========================================
# 5. 生成结果
# ==========================================
print("⚡ 开始生成提交文件...")
predictions = []

# 定义标准类别列表 (用于清洗)
VALID_LABELS = [
    "Explicit", "Dodging", "Implicit", "General", "Deflection",
    "Declining to answer", "Claims ignorance", "Clarification", "Partial/half-answer"
]

for index, row in tqdm(test_df.iterrows(), total=len(test_df)):
    raw_pred = get_prediction(row['interview_question'], row['interview_answer'])
    
    # 简单的清洗逻辑：
    # 如果模型生成了 "Explicit reply"，我们只保留 "Explicit" 吗？
    # 这里建议尽量保留模型原始输出，或者根据比赛的具体格式要求做后处理
    # 为了保险，我们做一个简单的匹配清洗
    clean_pred = raw_pred
    for valid in VALID_LABELS:
        if valid.lower() == raw_pred.lower():
            clean_pred = valid # 规范化大小写
            break
            
    predictions.append(clean_pred)

# ==========================================
# 6. 保存为 Submission.csv
# ==========================================
# 假设比赛要求两列：id, label
# 如果数据里没有id列，我们可能需要自己生成一个
submission_df = pd.DataFrame()

if 'id' in test_df.columns:
    submission_df['id'] = test_df['id']
else:
    submission_df['id'] = range(len(predictions))

submission_df['label'] = predictions

# 保存
submission_df.to_csv("submission.csv", index=False)
print("\n✅ 提交文件已生成：submission.csv")
print("快去看看里面的内容对不对！")