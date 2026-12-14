# function-call-ft：函数调用 LoRA 微调 + BFCL 自动化评测

一句话定位：**用 APIGen 60k 数据对 Qwen2.5-1.5B 做函数调用 LoRA SFT，用 BFCL v4 做三组对照自动化评测（基线 / 格式消融 / 微调），再用 Gradio Demo 上线体验 —— 评测 + 训练 + 应用三线闭环的一周业余项目。已全部跑通，结果见 [logs/RESULTS.md](logs/RESULTS.md)。**

**核心结果**：纯函数调用子集（2367 条）加权准确率 **66.50% → 73.04%（+6.54pt）**；
**v2 迭代**：混入 2000 条负样本修复 irrelevance 崩盘（21.26% → 50.27%，**+29pt**），
纯函数子集保持 72.45%（无回归），完整审计→修复→验证闭环见 [logs/RESULTS.md](logs/RESULTS.md)；
消融组证明提升来自训练而非格式对齐（零样本换格式反而 −11.7pt）；
负样本类别（irrelevance）如预期崩盘（无负样本训练数据的代价），已量化归档。

- 数据：[Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)（APIGen，CC BY 4.0），本机经 ModelScope 镜像 `AI-ModelScope/xlam-function-calling-60k` 下载
- 模型：Qwen2.5-1.5B-Instruct（主）/ Qwen2.5-3B-Instruct（备选），LoRA SFT，训练在租用 Linux GPU（AutoDL，12G 显存）
- 评测：BFCL（gorilla 仓库 `bfcl generate` / `bfcl evaluate` CLI），Python AST 类全覆盖 + relevance 三类
- 应用：魔搭创空间 Gradio Demo
- 国内网络约定：HF 走 `HF_ENDPOINT=https://hf-mirror.com`，GitHub clone 用 ghproxy 类镜像兜底，模型用 `modelscope` CLI 下载

## 项目结构

```
function-call-ft/
├── README.md                      # 本文件：项目总览 + 执行手册
├── data/
│   ├── raw/                       # xlam-function-calling-60k 原始数据（已下载，勿动）
│   └── llamafactory/              # 转换产物：train/val jsonl + dataset_info.json + manifest + preview
├── scripts/
│   ├── xlam_format.py             # 训练/评测共用的格式定义（唯一事实来源，改格式只改这里）
│   └── convert_xlam.py            # 原始数据 -> LLaMA-Factory messages 格式（已跑通）
├── train/
│   ├── qwen2.5-1.5b-lora-sft.yaml # 1.5B LoRA SFT（llamafactory-cli run）
│   ├── qwen2.5-3b-lora-sft.yaml   # 3B LoRA SFT（备选）
│   ├── merge-1.5b.yaml            # 1.5B LoRA 合并导出（llamafactory-cli export）
│   └── merge-3b.yaml              # 3B LoRA 合并导出
├── eval/
│   ├── README.md                  # 两阶段评测策略详解 + 常见坑
│   ├── setup_bfcl.sh              # GPU 机器一键装 BFCL（clone 三源兜底 + pip -e）
│   ├── run_bfcl.sh                # generate + evaluate 并按模型/时间戳归档
│   ├── patch_model_config.py      # 把本地合并模型注册进 BFCL model_config
│   └── bfcl_handler/
│       └── xlam_fc_handler.py     # Phase 2 训练格式对齐 handler 骨架
├── demo/
│   ├── app.py                     # Gradio 工具调用 Demo（本地/创空间两用）
│   └── requirements.txt
├── models/                        # 基座与合并后模型（GPU 机器上下载/导出，不入库）
├── saves/                         # LoRA adapter、checkpoint、loss 曲线（GPU 机器产出）
├── logs/                          # 评测归档 logs/bfcl/<模型名>/<时间戳>/
└── third_party/                   # gorilla 仓库 clone + bfcl_workdir（评测 cwd）
```

## 已产出数据（本机已完成）

转换脚本：`python scripts/convert_xlam.py --input data/raw/xlam_function_calling_60k.json --outdir data/llamafactory --n-train 20000 --n-val 500 --seed 42`（已跑通）

| 项 | 值 |
| --- | --- |
| 训练集 `xlam_fc_train.jsonl` | 20000 条，按答案数 1/2/3+ 分层抽样，seed=42 |
| 验证集 `xlam_fc_val.jsonl` | 500 条 |
| 调用数分布（训练集） | 单调用 47.4% / 双调用 42.4% / 3+ 调用 10.2% |
| 质检 audit | answer_refs_missing_tool=0、missing_required_args=0、unknown_param_type=0；extra_args=111（xlam 原生噪声，保留原样） |
| 长度（Qwen tokenizer 粗估） | p50=631 / p90=999 / p99=1414 / max=2640 tokens → `cutoff_len=4096` 零截断 |
| 数据集注册 | `dataset_info.json` 已注册 `xlam_fc_train` / `xlam_fc_val`（sharegpt/messages 格式） |

数据格式：system = `xlam_format.SYSTEM_PROMPT`，user = `# Tools + <tools> XML + # Query` 模板，
assistant = 裸 JSON 数组 `[{"name", "arguments"}]`。样例见 `data/llamafactory/preview.jsonl`。

## 快速开始

### 本机（Windows）已完成的部分

- [x] 原始数据经 ModelScope 镜像下载到 `data/raw/`
- [x] 格式转换 + 质检 + 分层抽样，产出 `data/llamafactory/`（见上表）
- [x] 全部训练/评测/应用配置文件与脚本（本仓库内容）

### GPU 机器上（Linux，全部命令从项目根目录 function-call-ft 运行）

> **双 venv 架构（实测踩坑后的定稿）**：llamafactory 0.9.3 钉死 `transformers<=4.52.4`，
> 与 vllm 0.11 的 `transformers>=4.55.2` 冲突，必须拆两个环境：
> `venv_fc_train`（训练+合并，llamafactory 官方钉子矩阵）和
> `venv_fc`（评测+Demo，torch 2.8 + vllm 0.11 + **transformers 4.55.2**——4.57 会因
> 移除 `all_special_tokens_extended` 让 vllm 起服务即炸，详见 eval/README.md 坑 8）。
> 国内网络：pip 走清华镜像 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。
> **注意**：pypi 版 llamafactory 0.9.3 用 `llamafactory-cli train`（不是 git main 的 `run`）。

```bash
# ===== 1) 训练环境 =====
python3 -m venv ~/venv_fc_train
~/venv_fc_train/bin/pip install -U pip
~/venv_fc_train/bin/pip install torch==2.8.0 torchvision==0.23.0   # 先单独装 torch
~/venv_fc_train/bin/pip install llamafactory==0.9.3 nltk jieba rouge-chinese matplotlib

# ===== 2) 评测环境 =====
python3 -m venv ~/venv_fc
~/venv_fc/bin/pip install -U pip
~/venv_fc/bin/pip install torch==2.8.0 torchvision==0.23.0
~/venv_fc/bin/pip install "vllm==0.11.0"
~/venv_fc/bin/pip install "transformers==4.55.2"   # 必须 <4.56，见坑 8
cd third_party/gorilla/berkeley-function-call-leaderboard && ~/venv_fc/bin/pip install -e . && cd ~/fc-ft

# ===== 3) 下载基座（ModelScope 免登录）=====
~/venv_fc_train/bin/pip install modelscope
modelscope download --model Qwen/Qwen2.5-1.5B-Instruct --local_dir models/Qwen2.5-1.5B-Instruct

# ===== 4) 训练（1.5B/20k×2ep 实测 2h41m @3080Ti 12G；batch2×accum8、cutoff2048 防 OOM）=====
~/venv_fc_train/bin/llamafactory-cli train train/qwen2.5-1.5b-lora-sft.yaml

# ===== 5) 合并（CPU，~1 分钟）=====
~/venv_fc_train/bin/llamafactory-cli export train/merge-1.5b.yaml

# ===== 6) BFCL 三组评测（注册条目 + 串行跑，每组实测 ~3 分钟）=====
~/venv_fc/bin/python eval/patch_model_config.py
export PATH=~/venv_fc/bin:$PATH
bash eval/run_bfcl.sh fcft-xlam-base-FC         models/Qwen2.5-1.5B-Instruct      # 消融
bash eval/run_bfcl.sh fcft-qwen2.5-1.5b-base-FC models/Qwen2.5-1.5B-Instruct      # 基线
bash eval/run_bfcl.sh fcft-xlam-qwen2.5-1.5b-FC models/qwen2.5-1.5b-fc-merged     # 微调

# ===== 7) Demo =====
~/venv_fc/bin/pip install -r demo/requirements.txt
~/venv_fc/bin/python demo/app.py    # 默认读 models/qwen2.5-1.5b-fc-merged，FC_MODEL_PATH 可覆盖
```

## 三组对照评测（已执行，结果见 logs/RESULTS.md）

| 组 | 注册名 | 权重 | Prompt 格式 | 回答的问题 |
|---|---|---|---|---|
| 基线 | fcft-qwen2.5-1.5b-base-FC | 基座原版 | Qwen 原生 FC 模板 | 基座本身什么水平 |
| 消融 | fcft-xlam-base-FC | 基座原版 | xlam 训练格式（零样本） | 提升是否只是格式对齐 |
| 微调 | fcft-xlam-qwen2.5-1.5b-FC | LoRA 合并模型 | xlam 训练格式（逐字节对齐） | 训练真实增益 |

Handler：`eval/bfcl_handler/fcft_qwen.py`（继承官方 SalesforceQwenHandler，
只重写 `_format_prompt`，格式快照 `fcft_xlam_format.py` = `scripts/xlam_format.py` 逐字节一致）。
registry 靠 `eval/patch_model_config.py` 幂等注入三个条目。

## 训练损失曲线

![训练损失曲线](logs/training_loss.png)

*LoRA SFT 训练全程（20k 样本 × 2 epochs，val_size 2% 内切验证）：loss 从随机初始化快速下降并平稳收敛。*

## 已知局限（均有实测数字）

1. **irrelevance 负样本缺失（已量化）**：APIGen 60k 全部 ≥1 次调用，微调后模型失去
   "不该调用"判断：irrelevance 66.67→3.75、live_irrelevance 58.48→9.50（−62.9/−48.9pt）。
   论文口径建议同时报纯函数调用子集（2367 条，+6.54pt）与负样本类别。改进路径：
   混入 query+`[]` 负样本或"无可用函数"训练桶做 v2 SFT。
2. **参数类型映射有损**：xlam 参数类型是 Python 风格标注（`List[int]`、`Callable[[float], float]` 等），
   转换时统一映射为 JSON Schema 类型（Callable→string），语义有损但 60k 全量无未知类型。
3. **评测覆盖范围**：只覆盖 AST + relevance 类别（11 类 3491 条），不含需要真实 API 的
   exec/rest 与 multi-turn（见 eval/README.md）；`bfcl evaluate` 全局 CSV 的聚合漏算
   simple_python，权威分数以 `score/<model>/non_live/BFCL_v4_simple_python_score.json` 为准。

## 一周执行清单（业余时间，按天）

| 天 | 目标 | 产出 / 验收 |
| --- | --- | --- |
| Day 1 | GPU 环境搭建 + modelscope 下基座 + 训练冒烟（截取数据跑几十 step） | `llamafactory-cli run` 无报错、loss 在降、12G 显存装得下 |
| Day 2 | 1.5B 全量训练（20k × 2 epoch）+ merge + 抽查推理 | `saves/qwen2.5-1.5b-fc/lora-sft`、`models/qwen2.5-1.5b-fc-merged`、loss 曲线 png |
| Day 3 | BFCL 环境 + Phase 1 评测：基座基线 + 微调模型 | `logs/bfcl/` 两组归档分数，第一张对比表 |
| Day 4 | 3B 备选训练（或 1.5B 调参一轮：lr / rank）+ 评测 | 第二组对比数据，定主推模型 |
| Day 5 | Phase 2 handler 适配（两处 TODO）+ 对齐评测 | Phase 1 vs Phase 2 分数差（量化 prompt 对齐收益） |
| Day 6 | Gradio Demo 上魔搭创空间 | Space 可访问链接，截图留档 |
| Day 7 | 整理 README / 结果表 / 简历叙事定稿 | 本仓库定稿版 |

> **预算提示**：12G 卡（4090/3080Ti/2080Ti 等）市价约 1~2.5 元/小时；1.5B 一轮约 4~8 小时、
> 3B 一轮约 8~16 小时，含试错全程预留 50~100 元量级。数据和环境已就绪，**换机器/续租 12G 卡
> 后按上面"GPU 机器上"的命令序列从头跑即可（即插即用）**。

## 简历叙事（"评测 + 训练 + 应用"三线闭环，带实测数字）

1. **训练侧**：基于 APIGen（60k，CC BY 4.0）分层抽样 2 万条，对 Qwen2.5-1.5B 做函数调用
   LoRA SFT（rank32 全线性层，20k×2ep，3080Ti 12G 实测 2h41m）；训练/评测 prompt 格式
   以单一模块（`xlam_format.py`）逐字节对齐。
2. **评测侧**：基于 BFCL v4 搭建**三组对照**自动化评测流水线（基线/格式消融/微调，11 类
   3491 条，generate+evaluate CLI + 时间戳归档），纯函数调用子集 **66.50%→73.04%（+6.54pt）**；
   消融组证明提升来自训练而非格式对齐（零样本换格式 −11.7pt），负样本能力损失被精确量化。
3. **应用侧**：合并后模型以 Gradio Demo 上线魔搭创空间，工具列表可编辑、即开即用。

> 面试追问的弹药：①"提升是不是 prompt 工程？"——消融组数据回答；
> ②"模型什么时候不该调用工具？"——irrelevance 崩盘数据 + v2 负样本混训方案；
> ③"怎么保证训练评测公平？"——单一格式模块逐字节复用的设计。

## 引用与数据许可

数据集：Salesforce/xlam-function-calling-60k（APIGen），License **CC BY 4.0**。

- **Gating 说明**：HuggingFace 端该数据集是 gated repo，需登录并同意使用条款后才能下载；
  国内免登录走 ModelScope 镜像 `AI-ModelScope/xlam-function-calling-60k`（本项目即用此路）。
- HF 端 Qwen2.5 模型同样需同意许可；ModelScope 免登录。

```bibtex
@article{liu2024apigen,
  title={APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets},
  author={Liu, Zuxin and Hoang, Thai and Zhang, Jianguo and Zhu, Ming and Lan, Tian and Kokane, Shirley and Tan, Juntao and Yao, Weiran and Liu, Zhiwei and Feng, Yihao and others},
  journal={arXiv preprint arXiv:2406.18518},
  year={2024}
}
```

- BFCL / gorilla 仓库：<https://github.com/ShishirPatil/gorilla>（评测代码在
  `berkeley-function-call-leaderboard/`，排行榜 <https://gorilla.cs.berkeley.edu/leaderboard.html>）
- 评测解码设置：temperature=0.001、top_p=1（对齐 BFCL 论文口径，demo/merge 推理保持一致）
