# RESTORE.md — 新服务器恢复指南（export_all.tar.gz）

## 包内容（路径均为 home 相对路径，解压到 $HOME 即复原）

| 路径 | 是什么 | 体积 | 可否再生 |
|---|---|---|---|
| `fc-ft/models/qwen2.5-1.5b-fc-merged/` | **微调合并模型（不可再生，核心资产）** | 3.1G | ❌ |
| `fc-ft/saves/` | LoRA adapter + checkpoint + loss 曲线 | ~0.5G | 训练 2.7h 可重训 |
| `fc-ft/data/llamafactory/` | SFT 训练数据（20k+500 jsonl + 注册表） | 53M | ✅ 本机脚本可重转 |
| `fc-ft/{scripts,train,eval,demo}` | 全部代码与配置（实测版） | 小 | — |
| `fc-ft/logs/` | BFCL 三组评测归档 + RESULTS.md | 67M | ❌（分数快照） |
| `fc-ft/third_party/.../BFCL_COMMIT.txt` | gorilla 版本记录（commit 6ea5797） | 1 行 | — |
| `tinyagent-pt/corpus/train.bin` | **预训练 token 流 1.4B token（不可再生成本高）** | 2.8G | 2.5h 流水线可重造 |
| `tinyagent-pt/corpus/holdout.txt` | 评测 holdout | 小 | ✅ |
| `tinyagent-pt/scripts/` | 模型/训练器/合成数据/分词器/预处理五件套 | 小 | — |
| `tinyagent-pt/tokenizer/` | 16k BPE 分词器 | 1.2M | ✅ |

**未打包（可低成本再生）**：基座模型 Qwen2.5-1.5B-Instruct（modelscope 8 秒重下）、
gorilla clone（GitHub 直连/镜像）、双 venv（按下方命令重建）、合成语料文本
（gen_synth.py seed=7 确定性再生，~30 分钟）。

**注意**：原服务器上 KIE 项目资产（qwen3vl 模型、output/、degen_test_v2 等）不在包里，
释放旧机器前请自行确认是否需要。

## 恢复步骤（新服务器，Ubuntu + NVIDIA GPU）

```bash
# 0) 解压（路径含 home/ubuntu/，任意用户名都对得上 ~）
cd ~ && tar xzf export_all.tar.gz --strip-components=1
# 若新机用户名不是 ubuntu，解压后目录结构直接就是 ~/fc-ft 和 ~/tinyagent-pt

# 1) 训练环境（fc-ft 训练 + tinyagent 预训练共用）
python3 -m venv ~/venv_fc_train
~/venv_fc_train/bin/pip install -U pip wheel setuptools -i https://pypi.tuna.tsinghua.edu.cn/simple
~/venv_fc_train/bin/pip install torch==2.8.0 torchvision==0.23.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
~/venv_fc_train/bin/pip install llamafactory==0.9.3 nltk jieba rouge-chinese matplotlib modelscope \
  -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2) 评测环境（BFCL + vllm；transformers 必须 4.55.2，见 fc-ft/eval/README.md 坑 8）
python3 -m venv ~/venv_fc
~/venv_fc/bin/pip install -U pip wheel setuptools -i https://pypi.tuna.tsinghua.edu.cn/simple
~/venv_fc/bin/pip install torch==2.8.0 torchvision==0.23.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
~/venv_fc/bin/pip install "vllm==0.11.0" -i https://pypi.tuna.tsinghua.edu.cn/simple
~/venv_fc/bin/pip install "transformers==4.55.2" gradio -i https://pypi.tuna.tsinghua.edu.cn/simple
cd ~/fc-ft/third_party/gorilla 2>/dev/null || mkdir -p ~/fc-ft/third_party && cd ~/fc-ft/third_party
git clone --depth 1 https://github.com/ShishirPatil/gorilla.git && cd gorilla/berkeley-function-call-leaderboard
git rev-parse HEAD > BFCL_COMMIT.txt
~/venv_fc/bin/pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
cd ~/fc-ft && ~/venv_fc/bin/python eval/patch_model_config.py

# 3) 基座模型（modelscope 免登录，秒级）
~/venv_fc_train/bin/pip install modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple
modelscope download --model Qwen/Qwen2.5-1.5B-Instruct --local_dir ~/fc-ft/models/Qwen2.5-1.5B-Instruct

# 4a) 继续预训练（TinyAgent，~100M，1.4B token 实测预算）
cd ~/tinyagent-pt
nohup ~/venv_fc_train/bin/python scripts/train.py --data corpus/train.bin \
  --tokenizer tokenizer/tokenizer.json --out ckpts \
  --seq-len 1024 --batch-size 32 --accum 2 --lr 3e-4 --tokens 1.4e9 \
  > logs/pretrain.log 2>&1 &
# 注：train.py 当前版本不接受 --tokenizer（分词在 prep 阶段已完成），该参数可忽略
# GPU 若 <12G 或 OOM：batch-size 16 --accum 4

# 4b) 续跑 fc-ft 相关：微调模型已合并（models/qwen2.5-1.5b-fc-merged），可直接评测/Demo
bash eval/run_bfcl.sh fcft-xlam-qwen2.5-1.5b-FC models/qwen2.5-1.5b-fc-merged   # 复验分数
FC_MODEL_PATH=~/fc-ft/models/qwen2.5-1.5b-fc-merged ~/venv_fc/bin/python demo/app.py
```

## 当前项目状态（迁移时刻）

- **fc-ft**：✅ 全部完成。三组 BFCL 评测 66.50→73.04（纯 FC 子集），结果与归档在包内
- **tinyagent-pt**：语料+分词器+打包 ✅ 完成（train.bin 1.4B token）；
  **预训练尚未开始**（在旧机磁盘 99% 没能点火）——新机恢复后从上面 4a 直接开跑
- 预训练参考时长：3080 Ti 12G 上 21k steps（32×2×1024）预计 8~14h，断点续训：
  加 `--resume` 重跑同一命令即可
