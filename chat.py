# chat.py
import os
import glob
import re
import gc
import torch
from unsloth import FastLanguageModel
from peft import PeftModel

# ==========================================
# 配置
# ==========================================
BASE_MODEL = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
ADAPTER_PATH = "./Qwen2.5-Cook-LoRA" # 训练生成的权重文件夹
DATA_PATH = "./HowToCook"            # 菜谱数据文件夹

class RecipeLoaderPro:
    def __init__(self, data_path):
        self.data_path = data_path
        self.recipes = {}
        self.titles = []
        self._load_all_recipes()

    def _slice_content(self, content):
        content = re.sub(r'!\[.*?\]\(.*?\)', '', content) 
        content = re.sub(r'\[.*?\]\(.*?\)', '', content) 
        
        start_markers = ["## 必备原料", "## 原料", "## 食材", "## 准备", "## 材料", "## 计算"]
        start_idx = -1
        for marker in start_markers:
            if marker in content:
                start_idx = content.index(marker)
                break
        
        if start_idx == -1: 
            return {"ingredients": "详见下方步骤", "steps": content}

        valid_content = content[start_idx:]
        
        step_markers = ["## 做法", "## 步", "## 操作", "## 制作"]
        split_idx = -1
        for marker in step_markers:
            if marker in valid_content:
                split_idx = valid_content.index(marker)
                break
        
        if split_idx != -1:
            ing_part = valid_content[:split_idx].strip()
            step_part = valid_content[split_idx:].strip()
        else:
            ing_part = valid_content
            step_part = "（未识别到独立步骤区，请参考全文）"

        ing_part = re.sub(r'## .*', '', ing_part).strip()
        return {"ingredients": ing_part, "steps": step_part, "full": content}

    def _load_all_recipes(self):
        print(f"📂 正在加载菜谱索引: {self.data_path} ...")
        md_files = glob.glob(os.path.join(self.data_path, "**", "*.md"), recursive=True)
        for filepath in md_files:
            filename = os.path.basename(filepath)
            if any(x in filename.upper() for x in ["README", "LICENSE", "TEMPLATE"]): continue
            title = os.path.splitext(filename)[0]
            if any(x in title for x in ["目录", "列表", "索引"]): continue
            try:
                with open(filepath, 'r', encoding='utf-8') as f: raw = f.read()
                sliced = self._slice_content(raw)
                self.recipes[title] = {
                    "title": title, "ingredients": sliced["ingredients"], 
                    "steps": sliced["steps"], "full_content": sliced["full"]
                }
                self.titles.append(title)
            except: continue
        self.titles.sort(key=len, reverse=True)
        print(f"✅ 加载完成，共 {len(self.titles)} 道菜。")

    def fuzzy_search(self, query):
        for title in self.titles:
            if query in title or title in query: return self.recipes[title]
        return None

class QwenChefPro:
    def __init__(self, base_model, adapter_path, data_path):
        self.loader = RecipeLoaderPro(data_path)
        self.current_recipe = None
        self.history = []
        
        print("🚀 加载模型中...")
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name = base_model, max_seq_length = 2048, dtype = None, load_in_4bit = True,
        )
        self.model = PeftModel.from_pretrained(self.model, adapter_path)
        FastLanguageModel.for_inference(self.model)
        print("👨‍🍳 厨师已就位！")

    def switch_recipe(self, recipe):
        self.current_recipe = recipe
        self.history = [] 
        print("="*50)
        print(f"🍳 当前菜谱：【{recipe['title']}】")
        print("="*50)
        print(f"📝 食材准备:\n{recipe['ingredients'][:300]}...")
        print("\n💡 提示：输入 '开始' 开始制作，或直接问 '土豆怎么切'")
        print("="*50 + "\n")

    def generate_reply(self, user_input):
        if not self.current_recipe: return "请先点菜 (输入菜名)。"
        
        is_start = any(k in user_input for k in ["开始", "第一步", "首先"])
        is_prep = any(k in user_input for k in ["食材", "准备", "清洗", "切"])
        special_instr = ""
        
        if is_start or is_prep:
            first_step = re.sub(r'^[\d\.\s]+', '', self.current_recipe['steps'].split('\n')[0])
            ing_info = f"食材清单：{self.current_recipe['ingredients']}" if is_prep else ""
            special_instr = f"\n【强制设定】用户在问第一步。核心操作是“{first_step}”。参考：{ing_info}。请口语化指导。"

        system_prompt = f"""你是一个专业的烹饪助手。
当前任务：指导用户制作【{self.current_recipe['title']}】。
【完整做法】
{self.current_recipe['steps']}
【指令】
1. 一步步指导，不要一次说完。
2. 严禁Markdown链接。
3. 口语化，不要说“第x步”。
{special_instr}
"""
        messages = [{"role": "system", "content": system_prompt}]
        if not (is_start or is_prep): messages.extend(self.history[-4:])
        messages.append({"role": "user", "content": user_input})

        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to("cuda")

        with torch.no_grad():
            outputs = self.model.generate(inputs, max_new_tokens=256, temperature=0.6, use_cache=True)
        
        resp = self.tokenizer.decode(outputs[0][len(inputs[0]):], skip_special_tokens=True)
        
        # 简单清洗
        resp = resp.replace(f"制作{self.current_recipe['title']}时", "").strip()
        self.history.append({"role": "user", "content": user_input})
        self.history.append({"role": "assistant", "content": resp})
        return resp

    def chat(self):
        print("\n👋 你好！我是 AI 厨师。想吃什么？")
        while True:
            try:
                q = input("👤 你: ").strip()
                if not q: continue
                if q.lower() in ['exit', '退出']: break
                
                recipe = self.loader.fuzzy_search(q)
                if recipe and (not self.current_recipe or recipe['title'] != self.current_recipe['title'] or len(q) < 5):
                    self.switch_recipe(recipe)
                    continue
                
                if not self.current_recipe:
                    print("❌ 没听懂，请直接说菜名 (如: 地三鲜)")
                    continue
                
                print(f"👨‍🍳 厨师: {self.generate_reply(q)}\n")
            except KeyboardInterrupt: break

if __name__ == "__main__":
    if not os.path.exists(ADAPTER_PATH):
        print(f"❌ 找不到权重文件夹: {ADAPTER_PATH}。请先运行 train.py")
    else:
        chef = QwenChefPro(BASE_MODEL, ADAPTER_PATH, DATA_PATH)
        chef.chat()