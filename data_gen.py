# data_gen.py
import os
import re
import json
import random
import glob

# ==========================================
# 配置
# ==========================================
DATA_REPO_URL = "https://github.com/Anduin2017/HowToCook.git"
LOCAL_DATA_DIR = "./HowToCook"
OUTPUT_FILE = "recipe_dataset.jsonl"

TEMPLATES = {
    "start": [
        "怎么做{title}？", "教我做{title}", "我想做{title}，请一步步教我", 
        "{title}的做法是什么？", "请指导我制作{title}", "今天想吃{title}，怎么弄？"
    ],
    "next_step": [
        "下一步做什么？", "然后呢？", "这一步做好了，接下来呢？", 
        "继续", "接着怎么做？", "OK，Next"
    ],
    "content_next_ask": [
        "我刚完成了“{curr_step}”，下一步是？",
        "“{curr_step}”这一步搞定了，接着呢？",
        "做{title}时，做完“{curr_step}”之后该干嘛？"
    ],
    "content_prev_ask": [
        "我准备做“{curr_step}”了，但在那之前应该先做什么？",
        "做“{curr_step}”的上一步是什么？",
        "等等，在“{curr_step}”之前，我需要完成哪一步？",
        "想要进行“{curr_step}”，前置步骤是啥？"
    ],
    "ingredient_ask": [
        "做{title}需要多少{ing}？", 
        "{ing}要放多少？",
        "请问{ing}的用量是多少？",
        "{title}里的{ing}准备多少合适？"
    ]
}

class UltimateRecipeParser:
    def __init__(self, data_path):
        self.data_path = data_path

    def clean_text(self, content):
        noise_pattern = r"如果您遵循本指南的制作流程而发现有问题或可以改进的流程.*?[Ii]ssue.*?[Pp]ull request.*"
        content = re.sub(noise_pattern, "", content, flags=re.IGNORECASE)
        content = content.replace("如果您遵循本指南的制作流程而发现有问题或可以改进的流程，请提出 Issue 或 Pull request 。", "")
        return content

    def clean_step_line(self, line):
        line = re.sub(r'!\[.*?\]\(.*?\)', '', line)
        line = re.sub(r'\[.*?\]\(.*?\)', '', line)
        line = re.sub(r'<.*?>', '', line)
        line = re.sub(r'^[\d\-\+\*\.]+\s*', '', line).strip()
        return line

    def parse_markdown_content(self, content):
        content = self.clean_text(content)
        data = {"title": "", "ingredients": {}, "steps": [], "tips": []}

        title_match = re.search(r'^#\s*(.+)', content)
        if title_match:
            raw_title = title_match.group(1).strip()
            if any(x in raw_title for x in ["难度", "列表", "菜单", "目录", "索引"]):
                return None
            data["title"] = raw_title
        else:
            return None

        calc_section = re.search(r'## 计算([\s\S]*?)##', content + "##")
        if calc_section:
            lines = calc_section.group(1).strip().split('\n')
            for line in lines:
                match = re.search(r'[\-\+]\s*(.+?)\s*[= ]\s*(.+)', line)
                if match:
                    data["ingredients"][match.group(1).strip()] = match.group(2).strip()

        ops_section = re.search(r'## 操作([\s\S]*?)##', content + "##")
        raw_lines = []
        if ops_section:
            raw_lines = ops_section.group(1).strip().split('\n')
        else:
            for line in content.split('\n'):
                if re.match(r'^[\d\-\+\*]\.?\s+', line) and "##" not in line:
                    raw_lines.append(line)

        for line in raw_lines:
            clean = self.clean_step_line(line)
            if clean and len(clean) >= 4 and ".md" not in line and "http" not in line:
                data["steps"].append(clean)

        tips_section = re.search(r'## 附加内容([\s\S]*?)(?:$|##)', content)
        if tips_section:
            lines = tips_section.group(1).strip().split('\n')
            for line in lines:
                clean = re.sub(r'^[\-\+\*]\s*', '', line).strip()
                if len(clean) > 5 and "http" not in clean:
                    data["tips"].append(clean)

        if len(data["steps"]) < 2: return None
        return data

    def generate_dataset(self):
        md_files = glob.glob(os.path.join(self.data_path, "**", "*.md"), recursive=True)
        # 过滤只保留 dishes 下的文件
        md_files = [f for f in md_files if "dishes" in f and "README" not in f]
        
        print(f"🔍 找到 {len(md_files)} 个菜谱文件，开始生成数据...")
        all_data = []
        stats = {"full": 0, "next": 0, "prev": 0, "ing": 0}

        for filepath in md_files:
            try:
                with open(filepath, 'rb') as f:
                    content = f.read().decode('utf-8', errors='ignore')
                
                recipe = self.parse_markdown_content(content)
                if not recipe: continue
                
                title = recipe["title"]
                steps = recipe["steps"]
                ingredients = recipe["ingredients"]
                
                # A. 完整流程
                messages = [{"role": "system", "content": "你是一个专业的烹饪助手。"}]
                if ingredients:
                    ing_str = "、".join([f"{k}{v}" for k,v in ingredients.items()])
                    intro = f"制作{title}需要：{ing_str}。\n准备好后请告诉我“开始”。"
                else:
                    intro = f"好的，我们开始做{title}。"
                
                messages.append({"role": "user", "content": random.choice(TEMPLATES["start"]).format(title=title)})
                messages.append({"role": "assistant", "content": intro})
                
                for i, step in enumerate(steps):
                    u = "开始" if i == 0 else random.choice(TEMPLATES["next_step"])
                    messages.append({"role": "user", "content": u})
                    messages.append({"role": "assistant", "content": f"第 {i+1} 步：{step}"})
                
                end_msg = f"{title}制作完成！"
                if recipe["tips"]: end_msg += "\n💡小贴士：" + random.choice(recipe["tips"])
                messages.append({"role": "user", "content": "做完了"})
                messages.append({"role": "assistant", "content": end_msg})
                all_data.append({"messages": messages})
                stats["full"] += 1

                # B. 正向预测
                step_range = range(len(steps)-1)
                if len(steps) > 10: step_range = random.sample(step_range, int(len(steps)*0.8))
                for i in step_range:
                    curr, next_s = steps[i], steps[i+1]
                    if len(curr) < 60:
                        q = random.choice(TEMPLATES["content_next_ask"]).format(title=title, curr_step=curr)
                        all_data.append({
                            "messages": [
                                {"role": "system", "content": "你是一个精准的烹饪导航助手。"},
                                {"role": "user", "content": q},
                                {"role": "assistant", "content": f"接下来是第 {i+2} 步：{next_s}"}
                            ]
                        })
                        stats["next"] += 1

                # C. 反向回溯
                if len(steps) > 1:
                    prev_range = range(1, len(steps))
                    if len(steps) > 10: prev_range = random.sample(prev_range, int(len(steps)*0.7))
                    for i in prev_range:
                        curr, prev = steps[i], steps[i-1]
                        if len(curr) < 60:
                            q = random.choice(TEMPLATES["content_prev_ask"]).format(title=title, curr_step=curr)
                            all_data.append({
                                "messages": [
                                    {"role": "system", "content": "你是一个逻辑严密的烹饪助手。"},
                                    {"role": "user", "content": q},
                                    {"role": "assistant", "content": f"在做“{curr}”之前，你需要先完成第 {i} 步：{prev}"}
                                ]
                            })
                            stats["prev"] += 1
                
                # D. 食材知识
                if ingredients:
                    ing_keys = list(ingredients.keys())
                    selected = random.sample(ing_keys, k=min(len(ing_keys), 3))
                    for ing in selected:
                        q = random.choice(TEMPLATES["ingredient_ask"]).format(title=title, ing=ing)
                        all_data.append({
                            "messages": [
                                {"role": "system", "content": "你是一个熟悉菜谱配料的厨师。"},
                                {"role": "user", "content": q},
                                {"role": "assistant", "content": f"制作{title}时，{ing}一般需要 {ingredients[ing]}。"}
                            ]
                        })
                        stats["ing"] += 1
            except Exception: continue

        print(f"✅ 生成统计: 流程({stats['full']}) | 正向({stats['next']}) | 反向({stats['prev']}) | 食材({stats['ing']})")
        return all_data

if __name__ == "__main__":
    if not os.path.exists(LOCAL_DATA_DIR):
        print(f"⬇️ 正在克隆数据集: {DATA_REPO_URL}")
        os.system(f"git clone --depth 1 {DATA_REPO_URL} {LOCAL_DATA_DIR}")
    
    parser = UltimateRecipeParser(LOCAL_DATA_DIR)
    data = parser.generate_dataset()
    random.shuffle(data)
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"💾 数据集已保存至: {OUTPUT_FILE}")