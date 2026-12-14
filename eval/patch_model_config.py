"""把 fc-ft 项目模型注册进 BFCL model_config。

针对 gorilla@6ea5797（bfcl_eval v4）实测结构编写：
- 本版 model_config.py 没有 Qwen2.5 本地条目（qwen3-* 走 DashScope API handler），
  所以用 "mistralai/Ministral-8B-Instruct-2410" 条目作为插入锚点；
- 权重路径统一通过 `bfcl generate --local-model-path` 传入（本版原生支持），
  条目只注册 handler 与元信息，不含本地路径。

注册三个条目（对照组设计）：
  fcft-qwen2.5-1.5b-base-FC    基线：基座模型 + Qwen 原生 FC 模板（QwenHandler）
  fcft-xlam-base-FC            消融：基座模型 + xlam 训练格式（只换格式、不训练）
  fcft-xlam-qwen2.5-1.5b-FC    主角：LoRA 微调模型 + xlam 训练格式

三个条目对应的 handler：
  QwenHandler       bfcl_eval 自带（Qwen 原生 chat template + 原生 tool call 解析）
  FcFtQwenHandler   eval/bfcl_handler/fcft_qwen.py，随 xlam_format 快照一起
                    拷入 bfcl_eval/model_handler/local_inference/（见 eval/README.md）

用法（venv_fc 激活后，从 ~/fc-ft 运行）：
    python eval/patch_model_config.py
幂等：重复运行自动跳过；修改前写 .bak 备份；写入前 compile() 语法自检。
"""

import argparse
import shutil
from pathlib import Path

IMPORT_ANCHOR = "from bfcl_eval.model_handler.local_inference.qwen import QwenHandler\n"
IMPORT_LINE = (
    "from bfcl_eval.model_handler.local_inference.fcft_qwen import FcFtQwenHandler\n"
)
ENTRY_ANCHOR = '    "mistralai/Ministral-8B-Instruct-2410": ModelConfig(\n'


def _entry(key: str, model_name: str, display: str, url: str, handler: str) -> str:
    return (
        f'    "{key}": ModelConfig(\n'
        f'        model_name="{model_name}",\n'
        f'        display_name="{display}",\n'
        f'        url="{url}",\n'
        f'        org="fc-ft",\n'
        f'        license="apache-2.0",\n'
        f"        model_handler={handler},\n"
        f"        input_price=None,\n"
        f"        output_price=None,\n"
        f"        is_fc_model=True,\n"
        f"        underscore_to_dot=False,\n"
        f"    ),\n"
    )


ENTRIES = (
    "    # ---- fc-ft 项目注册（本地权重经 --local-model-path 传入）----\n"
    + _entry(
        "fcft-qwen2.5-1.5b-base-FC",
        "fcft-qwen2.5-1.5b-base",
        "Qwen2.5-1.5B-Instruct baseline (FC)",
        "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct",
        "QwenHandler",
    )
    + _entry(
        "fcft-xlam-base-FC",
        "fcft-xlam-base",
        "Qwen2.5-1.5B-Instruct + xlam-format (ablation)",
        "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct",
        "FcFtQwenHandler",
    )
    + _entry(
        "fcft-xlam-qwen2.5-1.5b-FC",
        "fcft-xlam-qwen2.5-1.5b",
        "Qwen2.5-1.5B xlam-FT (ours)",
        "local://fc-ft/models/qwen2.5-1.5b-fc-merged",
        "FcFtQwenHandler",
    )
    + _entry(
        "fcft-xlam-qwen2.5-1.5b-v2",
        "fcft-xlam-qwen2.5-1.5b-v2",
        "Qwen2.5-1.5B xlam-FT v2 (negatives-mixed)",
        "local://fc-ft/models/qwen2.5-1.5b-fc-v2-merged",
        "FcFtQwenHandler",
    )
)


def main() -> None:
    ap = argparse.ArgumentParser(description="注册 fc-ft 模型条目到 BFCL model_config")
    ap.add_argument(
        "--bfcl-dir", type=Path,
        default=Path("third_party/gorilla/berkeley-function-call-leaderboard"),
    )
    args = ap.parse_args()
    target = args.bfcl_dir / "bfcl_eval" / "constants" / "model_config.py"
    if not target.exists():
        raise SystemExit(f"[fail] 找不到 {target}，先在项目根 clone gorilla 仓库")

    src = target.read_text(encoding="utf-8")
    if "FcFtQwenHandler" in src:
        print("[patch] 检测到已注册（幂等退出）")
        return
    if IMPORT_ANCHOR not in src or ENTRY_ANCHOR not in src:
        print("[patch] 插入锚点不存在，当前文件结构与预期不符。请手工做两处修改：")
        print(f'  1) 在 "{IMPORT_ANCHOR.strip()}" 之后加一行: {IMPORT_LINE.strip()}')
        print(f'  2) 在 "{ENTRY_ANCHOR.strip()}" 之前插入三个 ModelConfig 条目')
        raise SystemExit(3)

    backup = target.with_suffix(".py.bak")
    if not backup.exists():
        shutil.copy2(target, backup)
        print(f"[patch] 原文件已备份 -> {backup}")
    patched = src.replace(IMPORT_ANCHOR, IMPORT_ANCHOR + IMPORT_LINE, 1)
    patched = patched.replace(ENTRY_ANCHOR, ENTRIES + ENTRY_ANCHOR, 1)
    compile(patched, str(target), "exec")  # 语法自检，失败则抛异常且不写盘
    target.write_text(patched, encoding="utf-8")
    print(f"[patch] 3 个条目 + import 已写入 {target}")
    print("[patch] 验证: python -c \"from bfcl_eval.constants.model_config import local_inference_model_map; "
          "print([k for k in local_inference_model_map if k.startswith('fcft')])\"")


if __name__ == "__main__":
    main()
