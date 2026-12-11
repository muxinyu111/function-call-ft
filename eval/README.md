# eval/ —— BFCL v4 自动化评测（gorilla@6ea5797 实测通过）

对"基线 / 格式消融 / 微调"三组模型做 BFCL（Berkeley Function-Calling Leaderboard）对比评测。
本文档按 **gorilla commit 6ea5797（bfcl_eval v4）在 Ubuntu 22.04 + RTX 3080 Ti 12G 实测**编写，
所有命令在 Linux GPU 机器上、项目根目录 `~/fc-ft` 下运行（Windows 本机只做语法检查）。

## 三组对照实验设计

| 注册名（BFCL `--model`） | 权重 | Handler | 回答的问题 |
| --- | --- | --- | --- |
| `fcft-qwen2.5-1.5b-base-FC` | Qwen2.5-1.5B-Instruct 原版 | `QwenHandler`（Qwen 原生 FC 模板） | 基座本身什么水平 |
| `fcft-xlam-base-FC` | 同上 | `FcFtQwenHandler`（xlam 训练格式，零样本） | 提升里有多少纯粹来自格式对齐 |
| `fcft-xlam-qwen2.5-1.5b-FC` | LoRA 合并模型 | `FcFtQwenHandler`（训练逐字节对齐） | 真正的训练增益 |

面试可引用：消融组把"微调收益"和"prompt 工程收益"分开了。

## 环境架构（双 venv，重要）

| venv | 用途 | 关键版本 |
| --- | --- | --- |
| `~/venv_fc_train` | LLaMA-Factory 训练 + 合并 | 严格按 llamafactory 0.9.3 钉子（transformers 4.52.4 / pydantic 2.10.6） |
| `~/venv_fc` | BFCL 评测 + vLLM + Demo | torch 2.8.0+cu128 / vllm 0.11.0 / transformers 4.57.1 |

**为什么拆开**：llamafactory 0.9.3 钉死 `transformers<=4.52.4`，与 vllm 0.11 要求的
`transformers>=4.55.2` 正面冲突；单环境强行共存导入能过但训练/推理随时可能炸。

**为什么 BFCL 不装官方 extras**：pyproject 里 `oss_eval_vllm = ["vllm==0.8.5"]` 会把
vllm/torch 降级毁环境。实测本版 BFCL 的 handler 层不 import vllm，本地模型通过
**子进程方式调 `vllm serve`**（`--backend vllm`），环境里已有 vllm 0.11 即可。

## 使用步骤（实测命令）

```bash
# 0) 已完成（本机环境已就绪的可跳过）：双 venv、gorilla clone、pip install -e .
#    gorilla 仓库 commit 记录在 third_party/gorilla/berkeley-function-call-leaderboard/BFCL_COMMIT.txt

# 1) 注册三个模型条目（幂等，带 .bak 备份，写入后自动语法自检）
~/venv_fc/bin/python eval/patch_model_config.py

# 2) 冒烟验证（应打印三个 fcft-* 条目及其 handler）
~/venv_fc/bin/python -c "
from bfcl_eval.constants.model_config import local_inference_model_map, MODEL_CONFIG_MAPPING
fc = {k: v.model_handler.__name__ for k, v in local_inference_model_map.items() if k.startswith('fcft')}
print(fc); assert len(fc) == 3
assert all(k in MODEL_CONFIG_MAPPING for k in fc)
"

# 3) 三组评测（顺序建议：先消融组——它同时充当 BFCL×vllm 对接的首次联调）
bash eval/run_bfcl.sh fcft-xlam-base-FC         models/Qwen2.5-1.5B-Instruct
bash eval/run_bfcl.sh fcft-qwen2.5-1.5b-base-FC models/Qwen2.5-1.5B-Instruct
bash eval/run_bfcl.sh fcft-xlam-qwen2.5-1.5b-FC models/qwen2.5-1.5b-fc-merged

# 4) 快速联调可用单类别（~400 条，几分钟）：
bash eval/run_bfcl.sh fcft-xlam-base-FC models/Qwen2.5-1.5B-Instruct quick
```

评测数据**随 gorilla 仓库自带**（`bfcl_eval/data/BFCL_v4_*.json`，约 12M），无需联网下载。

## 评测类别（BFCL v4 命名，注意 simple 已拆分）

`run_bfcl.sh` 默认 `ast` 组 = python 单轮 AST 全集：

```
simple_python, multiple, parallel, parallel_multiple, irrelevance,
live_simple, live_multiple, live_parallel, live_parallel_multiple,
live_relevance, live_irrelevance
```

**不跑的类别及原因**：

- `exec_*` / `rest` / `sql`——需要真实 API key 联网执行，业余项目不配；
- `multi_turn_*`——另一套 state 执行器，成本高，非本项目重点；
- `simple_java` / `simple_javascript`——可选，想跑把类别名加进 `run_bfcl.sh` 的 `CATEGORIES`；
- irrelevance / live_relevance / live_irrelevance **必须跑**——负样本类别是本方案短板
  （APIGen 60k 全部 ≥1 调用），分数如实呈现。

## 产出目录

每次 `run_bfcl.sh` 在 `logs/bfcl/<模型名>/<时间戳>/` 下留档 `result/`（逐条生成结果）
和 `score/`（各分类别分数 + overall CSV），三组对比表直接读各目录里的 overall。

## 常见坑（实测遇到/规避的）

1. **不要装 `.[oss_eval_vllm]` extras**——会把 vllm 钉到 0.8.5 并拖垮 torch 2.8；直接
   `pip install -e .` 即可，vllm 走子进程调用。
2. **overrides 库强制类型注解**——自定义 handler 覆写 `_pre_query_processing_prompting`
   必须写成 `(self, test_entry: dict) -> dict`（父类带注解），少写 `-> dict` 直接 TypeError。
3. **model_config.py 里没有 `model_config` 变量**——本版是 `MODEL_CONFIG_MAPPING =`
   `{**api_inference_model_map, **local_inference_model_map, ...}`，自定义条目插进
   `local_inference_model_map`（`patch_model_config.py` 已自动处理）。
4. **本地模型条目不用复制官方 Qwen 条目**——本版没有 Qwen2.5 本地条目（qwen3-* 走
   DashScope API handler）；权重路径统一走 `--local-model-path`，条目只定 handler。
5. **result/score 写到 gorilla 仓库根目录，不是 cwd**——`RESULT_PATH` 相对
   berkeley-function-call-leaderboard 根文件夹。`run_bfcl.sh` 归档时从仓库根取，
   workdir 只当运行目录用。
6. **vllm serve 显存**——1.5B 模型默认 gpu-memory-utilization 足够；训练还在跑时**不要**
   同时开评测（12G 装不下训练 + vllm serve），严格串行。
7. **irrelevance 实测崩盘**——训练数据无"不该调用"负样本，微调组 irrelevance 3.75% /
   live_irrelevance 9.50%（基线 66.67/58.48），属预期，详见 `logs/RESULTS.md`；
   论文口径建议同时报"纯函数调用子集"（2367 条，微调 +6.54pt）和负样本类别。
8. **transformers 必须钉 4.55.2（venv_fc 评测环境）**——4.57.1 移除了
   `all_special_tokens_extended`，vllm 0.11 的 tokenizer 分组代码还在用，起服务即炸
   `AttributeError`；4.55.2 在 vllm 0.11 的 `>=4.55.2` 要求区间内且保留该 API。
9. **`--test-category` 支持逗号串**（`handle_multiple_input` 会拆），类别名用 v4 命名
   （`simple_python` 等）；`bfcl evaluate` 的全局 `data_overall.csv` 聚合漏算
   simple_python（Non-Live Simple 列显示 N/A），权威分数看
   `score/<model>/non_live/BFCL_v4_simple_python_score.json` 首行的 accuracy 字段。
10. **`pkill -f` 会自杀**——`pkill -f "vllm serve"` 会匹配到执行它的 shell 自己的命令行
    （参数字符串里就含 "vllm serve"）并把会话杀掉（连接莫名 255）。用
    `pkill -f "[v]llm serve"` 正则技巧规避；`pgrep` 做存活判断同理要加 `[r]` 前缀。
