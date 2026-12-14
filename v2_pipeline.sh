#!/usr/bin/env bash
# fc-ft v2 全自动流水线：环境 → 负样本 → 合并数据集 → 训练 → 合并 → BFCL 评测 → 自动对比
# 前置：compshare 实例在线，系统 python3 已有 torch 2.8 + transformers 4.55.2
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /root/fc-ft
M="-i https://pypi.tuna.tsinghua.edu.cn/simple"

echo "[v2-0] 训练环境（llamafactory 钉子矩阵，--system-site-packages 复用系统 torch）"
if [ ! -d ~/venv_ft_v2 ]; then
  python3 -m venv --system-site-packages ~/venv_ft_v2
  ~/venv_ft_v2/bin/pip install -q $M llamafactory==0.9.3 nltk jieba rouge-chinese matplotlib modelscope
  ~/venv_ft_v2/bin/pip cache purge >/dev/null 2>&1 || true
fi
echo "[v2-0b] 基座模型下载（modelscope 内网）"
modelscope download --model Qwen/Qwen2.5-1.5B-Instruct --local_dir models/Qwen2.5-1.5B-Instruct
~/venv_ft_v2/bin/python -c "import llamafactory, transformers; print('lf OK, transformers', transformers.__version__)"

echo "[v2-1] 负样本 2000 条"
python3 scripts/gen_negatives.py --xlam data/raw/xlam_function_calling_60k.json \
  --n 2000 --out data/llamafactory/negatives.jsonl --seed 99

echo "[v2-2] 合并数据集 20k 正 + 2k 负 -> xlam_fc_v2.jsonl 并注册"
cat data/llamafactory/xlam_fc_train.jsonl data/llamafactory/negatives.jsonl > data/llamafactory/xlam_fc_v2.jsonl
python3 - <<PYEOF
import json
p = "data/llamafactory/dataset_info.json"
info = json.load(open(p, encoding="utf-8"))
info["xlam_fc_v2"] = {"file_name": "xlam_fc_v2.jsonl", "formatting": "sharegpt",
                      "columns": {"messages": "messages"},
                      "tags": {"role_tag": "role", "content_tag": "content",
                               "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"}}
json.dump(info, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("registered xlam_fc_v2")
PYEOF

echo "[v2-3] 训练（4090 · batch16 · ~22k 样本 × 2ep ≈ 2.2h）"
~/venv_ft_v2/bin/llamafactory-cli train train/qwen2.5-1.5b-lora-sft-v2.yaml

echo "[v2-4] 合并导出 v2 模型"
~/venv_ft_v2/bin/llamafactory-cli export train/merge-1.5b-v2.yaml

echo "[v2-5] 评测环境（系统 python：vllm + bfcl_eval；system-site 已有 torch2.8/transformers4.55.2）"
if ! python3 -c "import vllm" 2>/dev/null; then
  python3 -m pip install -q $M "vllm==0.11.0"
fi
if ! python3 -c "import bfcl_eval" 2>/dev/null; then
  mkdir -p third_party && cd third_party
  [ -d gorilla ] || git clone --depth 1 https://github.com/ShishirPatil/gorilla.git
  cd gorilla/berkeley-function-call-leaderboard && git rev-parse HEAD > BFCL_COMMIT.txt
  python3 -m pip install -q $M -e . && cd /root/fc-ft
  python3 eval/patch_model_config.py
fi

echo "[v2-6] BFCL 评测 v2 模型（11 类；本版 BFCL 的 result/score 写到仓库根目录）"
mkdir -p /root/bfcl_work && cd /root/bfcl_work
export HF_ENDPOINT=https://hf-mirror.com
CATEGORIES="simple_python,multiple,parallel,parallel_multiple,irrelevance,live_simple,live_multiple,live_parallel,live_parallel_multiple,live_relevance,live_irrelevance"
bfcl generate --model fcft-xlam-qwen2.5-1.5b-v2 --test-category "$CATEGORIES" --backend vllm \
  --local-model-path /root/fc-ft/models/qwen2.5-1.5b-fc-v2-merged
bfcl evaluate --model fcft-xlam-qwen2.5-1.5b-v2 --test-category "$CATEGORIES"
BFR=/root/fc-ft/third_party/gorilla/berkeley-function-call-leaderboard
mkdir -p /root/fc-ft/logs/bfcl_v2_results
cp -r $BFR/result $BFR/score /root/fc-ft/logs/bfcl_v2_results/ 2>/dev/null || true
echo "[v2-DONE] v2 评测完成，分数在 /root/fc-ft/logs/bfcl_v2_results/"
