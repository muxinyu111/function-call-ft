#!/usr/bin/env bash
# BFCL（gorilla 仓库）评测环境一键安装脚本。
# 目标机器：Linux GPU（AutoDL 等）；本机 Windows 只做 bash -n 语法检查，不要求能跑。
# 用法（项目根目录 function-call-ft 下）：bash eval/setup_bfcl.sh
# 依赖：git / pip / 已激活的 conda 或 venv（建议独立环境，BFCL 的 vllm 依赖较重）
set -euo pipefail

# 国内网络：BFCL 拉数据集/模型走 hf-mirror（对脚本内所有 pip / bfcl 命令生效）
export HF_ENDPOINT="https://hf-mirror.com"

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GORILLA_DIR="$PROJECT_ROOT/third_party/gorilla"
REPO="https://github.com/ShishirPatil/gorilla.git"
# 官方地址失败时依次尝试 ghproxy 类镜像前缀兜底
MIRRORS=(
  "$REPO"
  "https://ghfast.top/$REPO"
  "https://mirror.ghproxy.com/$REPO"
)

mkdir -p "$PROJECT_ROOT/third_party"
if [ -d "$GORILLA_DIR/.git" ]; then
  echo "[setup] $GORILLA_DIR 已存在，跳过 clone"
else
  ok=0
  for url in "${MIRRORS[@]}"; do
    echo "[setup] git clone --depth 1 $url"
    if git clone --depth 1 "$url" "$GORILLA_DIR"; then ok=1; break; fi
    echo "[setup] clone 失败，换下一个源 ..."
  done
  if [ "$ok" -ne 1 ]; then
    echo "[setup] 所有源均 clone 失败，请检查网络或手动 clone 到 third_party/gorilla" >&2
    exit 1
  fi
fi

BFCL_DIR="$GORILLA_DIR/berkeley-function-call-leaderboard"
cd "$BFCL_DIR"
# 记录 commit，保证评测结果可复现、README 报告分数时可追溯版本
git rev-parse HEAD > BFCL_COMMIT.txt
echo "[setup] BFCL commit = $(cat BFCL_COMMIT.txt)（已记录到 $BFCL_DIR/BFCL_COMMIT.txt）"

# extras 名随大版本变化：v4 是 oss_eval_vllm，v3 是 oss_eval，失败自动降级
pip install -e ".[oss_eval_vllm]" || {
  echo "[setup] 不存在 extras oss_eval_vllm，降级尝试 v3 命名 oss_eval ..."
  pip install -e ".[oss_eval]"
}

bfcl --version
echo "[setup] 完成。注意：vllm 与 BFCL extras 有版本对应关系，"
echo "[setup] 若后续 generate 阶段报 vllm 兼容错误，按 bfcl 的 pyproject.toml 锁定 vllm 版本重装。"
