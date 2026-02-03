# -*- coding: utf-8 -*-
"""从 Qwen/Qwen3-Reranker-8B 拉取小文件到 template，不下载模型权重。使用代理 127.0.0.1:18081。"""
import os
import sys

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HTTP_PROXY"] = "http://127.0.0.1:18081"
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:18081"

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    os.system(f'"{sys.executable}" -m pip install huggingface_hub -q')
    from huggingface_hub import hf_hub_download

REPO_ID = "Qwen/Qwen3-Reranker-8B"
# 只拉取小文件，不拉取 .safetensors 等大文件
FILES = [".gitattributes", "README.md", "config.json", "generation_config.json", "tokenizer_config.json"]
local_dir = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(local_dir, "images"), exist_ok=True)

for fn in FILES:
    try:
        path = hf_hub_download(repo_id=REPO_ID, filename=fn, local_dir=local_dir, local_dir_use_symlinks=False)
        print("ok:", fn)
    except Exception as e:
        print("skip", fn, str(e))

# 模型卡片图：使用 HF 社交缩略图或占位，大图可由浏览器截图补充
try:
    import requests
except ImportError:
    os.system(f'"{sys.executable}" -m pip install requests -q')
    import requests
proxies = {"http": "http://127.0.0.1:18081", "https": "http://127.0.0.1:18081"}
img_url = "https://cdn-thumbnails.hf-mirror.com/social-thumbnails/models/Qwen/Qwen3-Reranker-8B.png"
img_path = os.path.join(local_dir, "images", "qwen3_reranker_8b_model_page.png")
try:
    r = requests.get(img_url, timeout=30, proxies=proxies)
    r.raise_for_status()
    with open(img_path, "wb") as f:
        f.write(r.content)
    print("ok: images/qwen3_reranker_8b_model_page.png")
except Exception as e:
    print("skip image", str(e))
