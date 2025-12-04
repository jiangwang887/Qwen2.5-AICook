# 🍳 Qwen2.5-Cook: 智能烹饪思维链助手

基于 Qwen2.5-7B-Instruct 模型，利用 Unsloth 框架和 QLoRA 技术微调而成的垂直领域烹饪助手。本项目旨在解决通用大模型在烹饪领域逻辑缺失（如步骤依赖）和数值幻觉（如调料用量错误）的问题。

## 📂 项目结构

```text
.
├── Qwen2.5-Cook-LoRA_Weights/  # 训练好的 LoRA 权重适配器 (可以直接加载用于推理)
├── chat.py                     # 推理脚本：加载模型与权重，进行对话交互
├── data_gen.py                 # 数据处理脚本：负责清洗 HowToCook 数据并生成训练格式
├── train.py                    # 训练脚本：基于 Unsloth 的 QLoRA 微调流程
├── requirements.txt            # 项目依赖库
└── README.md                   # 项目说明文档
🚀 快速开始
1. 环境准备

建议使用 Python 3.10+ 和 CUDA 环境。

code
Bash
download
content_copy
expand_less
# 克隆本项目
git clone [你的仓库地址]
cd [你的仓库目录]

# 安装依赖
pip install -r requirements.txt

注意: 本项目使用了 unsloth 进行加速，请确保你的环境支持该库（推荐使用 Linux + NVIDIA GPU）。

2. ⚠️ 数据集说明 (重要)

本项目仓库不包含原始训练数据集。

微调数据来源于开源项目 HowToCook。如果你想要重新复现数据处理和训练过程，请按照以下步骤操作：

前往 HowToCook GitHub 仓库 下载源码。

将下载后的 HowToCook 文件夹放置在本项目根目录下（或者在运行 data_gen.py 时指定路径）。

运行数据处理脚本生成微调数据集：

code
Bash
download
content_copy
expand_less
python data_gen.py

该脚本会清洗 Markdown 格式的菜谱，提取思维链（CoT）数据，并保存为 jsonl 格式。

3. 模型微调 (可选)

如果你已经下载了数据集并完成了数据生成，可以运行以下命令开始微调：

code
Bash
download
content_copy
expand_less
python train.py

训练完成后，LoRA 权重将保存在 Qwen2.5-Cook-LoRA_Weights 目录中。

4. 推理对话 (Chat)

本项目已包含微调后的权重文件 Qwen2.5-Cook-LoRA_Weights。你可以直接运行以下命令启动对话助手，体验烹饪问答：

code
Bash
download
content_copy
expand_less
python chat.py

示例输入：

"做红烧肉需要多少冰糖？"
"我准备炸土豆了，在这之前需要先做什么？"

🛠️ 技术栈

Base Model: Qwen2.5-7B-Instruct

Fine-tuning Framework: Unsloth (加速训练，降低显存占用)

Method: QLoRA (4-bit Quantization + LoRA Adapters)

Data Engineering: 自研 UltimateRecipeParser 清洗算法 + CoT 思维链增强

📄 License

本项目代码遵循 MIT License。微调使用的 HowToCook 数据集遵循其原有的开源协议。

