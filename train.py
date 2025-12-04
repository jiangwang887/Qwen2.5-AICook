# train.py
import os
import json
import torch
from unsloth import FastLanguageModel
from datasets import Dataset
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth.chat_templates import get_chat_template

# ==========================================
# 配置
# ==========================================
DATA_FILE = "recipe_dataset.jsonl"
OUTPUT_DIR = "Qwen2.5-Cook-LoRA"
MAX_SEQ_LENGTH = 2048

def train():
    # 1. 显卡设置
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["WANDB_DISABLED"] = "true"

    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"❌ 未找到数据集 {DATA_FILE}，请先运行 data_gen.py")

    # 2. 加载模型
    print("⬇️ 正在加载 Qwen2.5-7B-Instruct...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
        max_seq_length = MAX_SEQ_LENGTH,
        dtype = None,
        load_in_4bit = True,
    )

    # 3. LoRA 配置
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj"],
        lora_alpha = 16,
        lora_dropout = 0,
        bias = "none",
        use_gradient_checkpointing = "unsloth",
        random_state = 3407,
    )

    # 4. 数据处理
    data_list = []
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip(): data_list.append(json.loads(line))
            
    dataset = Dataset.from_list(data_list)
    
    tokenizer = get_chat_template(
        tokenizer,
        chat_template = "qwen-2.5",
        mapping = {"role": "from", "content": "value", "user": "human", "assistant": "gpt"},
    )

    def formatting_prompts_func(examples):
        convos = examples["messages"]
        texts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=False) for c in convos]
        return {"text": texts}

    dataset = dataset.map(formatting_prompts_func, batched=True)

    # 5. 训练参数
    training_args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 50,
        num_train_epochs = 2,
        learning_rate = 2e-4,
        fp16 = True,
        bf16 = False,
        logging_steps = 10,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "checkpoints",
        report_to = "none",
    )

    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = dataset,
        dataset_text_field = "text",
        max_seq_length = MAX_SEQ_LENGTH,
        dataset_num_proc = 2,
        args = training_args,
    )

    print("🚀 开始微调...")
    trainer.train()

    # 6. 保存
    print(f"💾 保存模型至 {OUTPUT_DIR}...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    train()