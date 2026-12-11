#!/usr/bin/env bash
# BFCL 批量评测入口：对指定模型跑 generate + evaluate，并把 result/ score/ 归档到
# logs/bfcl/<模型名>/<时间戳>/，方便"基线 / 格式消融 / 微调"三组评测留档对比。
# 用法（项目根目录 ~/fc-ft 下，已激活 venv_fc）：
#   bash eval/run_bfcl.sh <注册模型名> <本地ckpt路径> [类别组]
# 三组评测（注册见 eval/patch_model_config.py）：
#   bash eval/run_bfcl.sh fcft-qwen2.5-1.5b-base-FC     models/Qwen2.5-1.5B-Instruct      # 基线
#   bash eval/run_bfcl.sh fcft-xlam-base-FC             models/Qwen2.5-1.5B-Instruct      # 格式消融
#   bash eval/run_bfcl.sh fcft-xlam-qwen2.5-1.5b-FC     models/qwen2.5-1.5b-fc-merged     # 微调模型
# 前置：venv_fc 里已 pip install -e BFCL 且已跑 patch_model_config.py（见 eval/README.md）
set -euo pipefail

export HF_ENDPOINT="https://hf-mirror.com"   # BFCL 拉评测数据集走镜像

MODEL_NAME="${1:?用法: bash eval/run_bfcl.sh <注册模型名> <本地ckpt路径> [类别组]}"
LOCAL_CKPT="${2:?缺少本地 ckpt 路径（本版 BFCL 本地模型必须 --local-model-path）}"
GROUP="${3:-ast}"

# 相对路径立刻解析成绝对路径：本脚本稍后会 cd 进 workdir，
# 相对路径传给 bfcl 会按 workdir 解析而失效（实测踩过的坑）
case "$LOCAL_CKPT" in
  /*) ;;  # 已是绝对路径
  *)  LOCAL_CKPT="$PWD/${LOCAL_CKPT#./}" ;;
esac

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKDIR="$PROJECT_ROOT/third_party/bfcl_workdir"
mkdir -p "$WORKDIR"
# BFCL 把 result/ score/ 写到当前工作目录，必须切到独立目录跑，避免污染 gorilla 仓库
cd "$WORKDIR"

# BFCL v4 类别命名（simple 拆成 simple_python/simple_java/simple_javascript）。
# ast 组 = python 单轮 AST 全集：
#   - 避开 exec/rest（需要真实 API key 联网执行）与 multi-turn（另一套执行器，成本高）
#   - java/javascript 可选，默认不跑（见 eval/README.md）
#   - irrelevance / live_relevance / live_irrelevance 保留：负样本类别是本方案短板，必须测
case "$GROUP" in
  ast)   CATEGORIES="simple_python,multiple,parallel,parallel_multiple,irrelevance,live_simple,live_multiple,live_parallel,live_parallel_multiple,live_relevance,live_irrelevance" ;;
  quick) CATEGORIES="simple_python" ;;
  *)     CATEGORIES="$GROUP" ;;
esac
echo "[run] 类别组 $GROUP: $CATEGORIES"

# 本版 BFCL 本地模型无纯 torch 后端，走 vllm serve 子进程（venv_fc 内 vllm 0.11）
GEN_ARGS=(
  --model "$MODEL_NAME"
  --test-category "$CATEGORIES"
  --backend vllm
  --local-model-path "$LOCAL_CKPT"
)
echo "[run] bfcl generate: $MODEL_NAME (ckpt: $LOCAL_CKPT)"
bfcl generate "${GEN_ARGS[@]}"

echo "[run] bfcl evaluate: $MODEL_NAME"
bfcl evaluate --model "$MODEL_NAME" --test-category "$CATEGORIES"

STAMP="$(date +%Y%m%d_%H%M%S)"
DEST="$PROJECT_ROOT/logs/bfcl/$MODEL_NAME/$STAMP"
mkdir -p "$DEST"
# 实测：本版 BFCL 的 result/score 写到 gorilla 仓库根的 result/ score/（相对仓库根，
# 不是 cwd！），归档时从那里取
BFCL_ROOT="$PROJECT_ROOT/third_party/gorilla/berkeley-function-call-leaderboard"
if [ -d "$BFCL_ROOT/result" ]; then cp -r "$BFCL_ROOT/result" "$DEST/"; fi
if [ -d "$BFCL_ROOT/score" ];  then cp -r "$BFCL_ROOT/score"  "$DEST/"; fi
echo "[run] result/ score/ 已归档 -> $DEST"
echo "[run] 总分见 $DEST/score/ 下 *_overall.csv（各分类别分数在同目录其他 csv/json）"
