import os
import json
import random

data_root = "/root/autodl-tmp/UCMerced_LandUse_RGB_PNG"
save_path = "/root/autodl-tmp/NLPrompt/datasets/uc_merced_split.json"

# 【关键修复】加上了 "not d.startswith('.')" 强行过滤隐藏文件
categories = sorted([d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d)) and not d.startswith('.')])
dataset_split = {"train": [], "val": [], "test": []}

for label_idx, cat in enumerate(categories):
    cat_path = os.path.join(data_root, cat)
    images = sorted([img for img in os.listdir(cat_path) if img.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    random.seed(42)
    random.shuffle(images)
    
    n = len(images)
    res = {
        "train": images[:int(n*0.7)], 
        "val": images[int(n*0.7):int(n*0.8)], 
        "test": images[int(n*0.8):]
    }
    
    for split_name, img_list in res.items():
        for img_name in img_list:
            dataset_split[split_name].append({
                "impath": os.path.join(data_root, cat, img_name),
                "label": label_idx,
                "classname": cat
            })

with open(save_path, 'w', encoding='utf-8') as f:
    json.dump(dataset_split, f, indent=4)

print(f"成功！已生成干净的划分文件，当前总类别数: {len(categories)}")
