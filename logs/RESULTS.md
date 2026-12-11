# BFCL v4 评测结果（gorilla@6ea5797，2026-12-10）

模型：Qwen2.5-1.5B-Instruct，LoRA rank32/alpha64/all-linear，xlam-20k 子集 SFT 2 epochs
（train_loss 0.0265，2h41m @ RTX 3080 Ti 12G）。评测解码 temperature=0.001 / top_p=1，
vllm 0.11 后端，11 类 python AST 类别全集，共 3491 条。

## 三组对照

| 组 | 注册名 | 权重 | Prompt 格式 |
|---|---|---|---|
| 基线 | fcft-qwen2.5-1.5b-base-FC | 基座原版 | Qwen 原生 FC 模板 |
| 消融 | fcft-xlam-base-FC | 基座原版 | xlam 训练格式（零样本） |
| 微调 | fcft-xlam-qwen2.5-1.5b-FC | LoRA 合并 | xlam 训练格式（训练对齐） |

## Per-category 准确率（correct/total）

| 类别 | 基线 | 消融 | 微调 (ours) | Δ(微调−基线) |
|---|---|---|---|---|
| simple_python (400) | 86.00 | 86.75 | **87.00** | +1.0 |
| multiple (200) | 85.00 | 79.00 | **88.00** | +3.0 |
| parallel (200) | 70.50 | 63.00 | **79.50** | +9.0 |
| parallel_multiple (200) | 64.50 | 31.50 | **71.00** | +6.5 |
| live_simple (258) | 64.73 | 60.47 | **73.64** | +8.9 |
| live_multiple (1053) | 56.70 | 40.08 | **64.01** | +7.3 |
| live_parallel (16) | 43.75 | 43.75 | **50.00** | +6.3 |
| live_parallel_multiple (24) | 25.00 | 33.33 | **66.67** | +41.7 |
| live_relevance (16) | 81.25 | 62.50 | **100.00** | +18.8 |
| irrelevance (240) | **66.67** | 70.83 | 3.75 | −62.9 |
| live_irrelevance (884) | **58.48** | 72.17 | 9.50 | −48.9 |

## 加权微平均

| 口径 | 基线 | 消融 | 微调 (ours) |
|---|---|---|---|
| 全部 11 类（3491 条） | 64.48% | 60.30% | 52.19% |
| **纯函数调用子集**（去掉 irrelevance/live_irrelevance，2367 条） | 66.50% | 54.80% | **73.04%（+6.54pt）** |

## 三条结论

1. **训练真实有效**：纯函数调用子集 66.50% → 73.04%（+6.54pt）。并行类提升最大
   （parallel +9.0、live_parallel_multiple +41.7），正是 xlam 数据里并行调用样本
   （2+ calls 占比 ~52%）训练最充分的能力。
2. **格式对齐本身是有害的，训练才是关键**：消融组（同格式零样本）54.80%，比基线
   还低 11.7pt——排除了"提升来自 prompt 工程"的替代解释。这是三组对照设计的价值。
3. **负样本代价被精确量化**：APIGen 60k 全部 ≥1 次调用，微调后模型失去"不该调用"
   的判断（irrelevance 66.67→3.75）。改进路径明确：混入负样本（query + `[]` 答案）
   或"无可用函数"训练桶做 v2。

## 复现

- 分数归档：`logs/bfcl/<模型名>/<时间戳>/`（result + score 全量）
- 本目录 `bfcl_scores_v1/` 为本次评测的全套分数快照
- 评测命令与环境见 `eval/README.md`
