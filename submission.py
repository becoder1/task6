import pandas as pd
import zipfile
import os

# ==========================================
# 1. 配置
# ==========================================
# 输入文件：你的预测结果 CSV
input_file = "fusion_best_w0.75_0.25.csv" 

# 输出配置：Codabench 要求极其严格
output_filename = "prediction"  # 必须叫这个，不能有 .txt 或 .csv 后缀
zip_filename = "submission_codabench.zip"

# ==========================================
# 2. 读取与处理
# ==========================================
print(f"📦 正在读取: {input_file} ...")
df = pd.read_csv(input_file)

# 自动查找预测列
# 优先找 'pred_best_fusion'，其次找 'label'，最后默认取最后一列
if 'pred_best_fusion' in df.columns:
    preds = df['pred_best_fusion']
    print("✅ 找到列名: pred_best_fusion")
elif 'label' in df.columns:
    preds = df['label']
    print("✅ 找到列名: label")
else:
    preds = df.iloc[:, -1]
    print(f"⚠️ 未找到标准列名，默认使用最后一列: {df.columns[-1]}")

# ==========================================
# 3. 数据验证 (关键步骤)
# ==========================================
# Codabench 要求必须是具体的文本标签，而不是数字
valid_labels = {"Clear Reply", "Ambivalent", "Clear Non-Reply"}

# 检查数据中是否包含非法值（防止提交报错）
unique_preds = set(preds.unique())
if not unique_preds.issubset(valid_labels):
    print("\n❌ 警告：你的预测结果中包含 Codabench 不识别的标签！")
    print(f"你的标签: {unique_preds}")
    print(f"官方要求: {valid_labels}")
    print("请检查你的输入文件是否已经是转换过的数字？如果是，请还原为文本。")
    # 如果不仅是数字，这里可以尝试反向映射（如果你的输入是 0,1,2，取消下面注释可自动修复）
    # id_to_label = {0: "Clear Reply", 1: "Ambivalent", 2: "Clear Non-Reply"}
    # preds = preds.map(id_to_label)
else:
    print("✅ 标签格式检查通过 (文本格式)。")

# ==========================================
# 4. 生成无后缀文件
# ==========================================
# 要求：
# 1. 只有一列
# 2. 没有 Header (表头)
# 3. 没有 Index (索引)
print(f"📄 正在生成无后缀文件: {output_filename}")

# header=False 去掉列名，index=False 去掉行号
preds.to_csv(output_filename, index=False, header=False)

# ==========================================
# 5. 打包 (Zip)
# ==========================================
print(f"🤐 正在打包为: {zip_filename}")

# 确保压缩包里直接是 prediction 文件，而不是文件夹
with zipfile.ZipFile(zip_filename, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    zf.write(output_filename)

print("\n" + "="*50)
print("🎉 准备就绪！")
print(f"👉 请上传文件: {zip_filename}")
print("="*50)

# 预览文件内容，确保符合官方 sample
print("文件内容预览 (前5行):")
try:
    with open(output_filename, 'r') as f:
        # 读取前几行打印出来给用户确认
        for _ in range(5):
            line = f.readline()
            print(f"[{line.strip()}]") 
except FileNotFoundError:
    print("文件创建失败")

print("="*50)
print("请确保预览中显示的是 'Ambivalent', 'Clear Reply' 等英文单词，而不是数字。")