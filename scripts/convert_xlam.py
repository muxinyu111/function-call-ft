"""xlam-function-calling-60k -> LLaMA-Factory SFT (messages) 格式转换。

用法（本机或任意 CPU 环境，无需 GPU/torch）：
    python scripts/convert_xlam.py \
        --input data/raw/xlam_function_calling_60k.json \
        --outdir data/llamafactory \
        --n-train 20000 --n-val 500 --seed 42

产出：
    data/llamafactory/xlam_fc_train_<n>.jsonl   训练集（stratified 按答案数分层）
    data/llamafactory/xlam_fc_val_<n>.jsonl     验证集
    data/llamafactory/dataset_info.json         LLaMA-Factory 数据集注册
    data/llamafactory/manifest_<n>.json         统计信息（长度分布/类型直方图/质检计数）
    data/llamafactory/preview_<n>.jsonl         前 3 条样例，人工抽查用

质检项（只统计告警，不中断）：
    - answers 中引用的函数名不在 tools 里
    - answers 缺少 required 参数 / 出现 schema 外的参数名
    - tools 参数类型不在已知映射表
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from xlam_format import (SYSTEM_PROMPT, build_user_message, format_answer,
                         parse_xlam_type, xlam_tools_to_bfcl_style)


def load_records(path: Path) -> list:
    raw = path.read_text(encoding="utf-8")
    stripped = raw.lstrip()
    if stripped.startswith("["):
        return json.loads(raw)
    # 兜底：JSONL
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def audit_record(rec: dict) -> Counter:
    """单条质检，返回告警 Counter（不动数据本身）。"""
    warns = Counter()
    tools = json.loads(rec["tools"])
    answers = json.loads(rec["answers"])
    tool_names = {t["name"] for t in tools}
    for t in tools:
        for pname, spec in (t.get("parameters") or {}).items():
            if isinstance(spec, dict):
                if parse_xlam_type(spec.get("type", "")) is None:
                    warns["unknown_param_type"] += 1
    for a in answers:
        if a["name"] not in tool_names:
            warns["answer_refs_missing_tool"] += 1
        # required 参数缺失检查（xlam 扁平格式下 required=true 的都必须给值）
        for t in tools:
            if t["name"] != a["name"]:
                continue
            req = {p for p, s in (t.get("parameters") or {}).items()
                   if isinstance(s, dict) and s.get("required")}
            given = set(a.get("arguments") or {})
            warns["missing_required_args"] += len(req - given)
            warns["extra_args"] += len(given - set(t.get("parameters") or {}))
    return warns


def convert_record(rec: dict) -> dict:
    """xlam 原始记录 -> LLaMA-Factory messages 格式。保留 id 便于溯源。"""
    tools = json.loads(rec["tools"])
    answers = json.loads(rec["answers"])
    return {
        "id": rec.get("id"),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_message(rec["query"], xlam_tools_to_bfcl_style(tools))},
            {"role": "assistant", "content": format_answer(answers)},
        ],
        "_meta": {  # LLaMA-Factory 会忽略多余字段；评测/分析时可用来切片
            "n_tools": len(tools),
            "n_answers": len(answers),
        },
    }


def stratified_sample(records: list, n_train: int, n_val: int, seed: int) -> tuple[list, list]:
    """按 answers 数量分桶（1 / 2 / 3+）分层抽样，保持分布一致。返回 [record, ...]"""
    rng = random.Random(seed)
    buckets: dict[int, list[int]] = {}
    for i, rec in enumerate(records):
        b = min(len(json.loads(rec["answers"])), 3)
        buckets.setdefault(b, []).append(i)
    total = n_train + n_val
    pool_size = len(records)
    if total > pool_size:
        raise SystemExit(f"请求 {total} 条，但数据池只有 {pool_size} 条")
    train_idx: list[int] = []
    val_idx: list[int] = []
    for b, pool in sorted(buckets.items()):
        take = round(len(pool) / pool_size * total)
        rng.shuffle(pool)
        got = pool[:take]
        val_n = round(len(got) / total * n_val)
        val_idx.extend(got[:val_n])
        train_idx.extend(got[val_n:])
    # 舍入误差补齐
    chosen = set(train_idx) | set(val_idx)
    remaining = [i for i in range(pool_size) if i not in chosen]
    rng.shuffle(remaining)
    while len(train_idx) < n_train and remaining:
        train_idx.append(remaining.pop())
    while len(val_idx) < n_val and remaining:
        val_idx.append(remaining.pop())
    return [records[i] for i in train_idx[:n_train]], [records[i] for i in val_idx[:n_val]]


def write_jsonl(path: Path, rows: list) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("data/raw/xlam_function_calling_60k.json"))
    ap.add_argument("--outdir", type=Path, default=Path("data/llamafactory"))
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dataset-alias-suffix", type=str, default="",
                    help="dataset_info.json 里注册名后缀，跑多份数据实验时区分用")
    args = ap.parse_args()

    records = load_records(args.input)
    print(f"[load] {len(records)} records from {args.input}")

    total_warns = Counter()
    for rec in records:
        total_warns += audit_record(rec)
    n = len(records)
    print(f"[audit] answer_refs_missing_tool={total_warns['answer_refs_missing_tool']/n:.4%} 条记录均值 | "
          f"missing_required_args={total_warns['missing_required_args']} | extra_args={total_warns['extra_args']} | "
          f"unknown_param_type={total_warns['unknown_param_type']}")

    train, val = stratified_sample(records, args.n_train, args.n_val, args.seed)
    train_conv = [convert_record(r) for r in train]
    val_conv = [convert_record(r) for r in val]

    # 长度统计（字符数 -> 粗估 token，Qwen 英文 ~3.5 chars/token）
    def total_chars(m: dict) -> int:
        return sum(len(x["content"]) for x in m["messages"])
    lens = sorted(total_chars(m) for m in train_conv)
    p = lambda q: lens[int(len(lens) * q)]
    print(f"[len] chars p50={p(.5)} p90={p(.9)} p99={p(.99)} max={lens[-1]} | "
          f"tokens≈ p50={p(.5)/3.5:.0f} p90={p(.9)/3.5:.0f} p99={p(.99)/3.5:.0f} max={lens[-1]/3.5:.0f}")

    args.outdir.mkdir(parents=True, exist_ok=True)
    suffix = args.dataset_alias_suffix
    train_name = f"xlam_fc_train{suffix}"
    val_name = f"xlam_fc_val{suffix}"
    train_file = f"{train_name}.jsonl"
    val_file = f"{val_name}.jsonl"
    write_jsonl(args.outdir / train_file, train_conv)
    write_jsonl(args.outdir / val_file, val_conv)
    write_jsonl(args.outdir / f"preview{suffix}.jsonl", train_conv[:3])

    # dataset_info.json：merge 语义（同名键覆盖），方便跑多份数据配置
    info_path = args.outdir / "dataset_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    tags = {"role_tag": "role", "content_tag": "content",
            "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"}
    info[train_name] = {"file_name": train_file, "formatting": "sharegpt",
                        "columns": {"messages": "messages"}, "tags": tags}
    info[val_name] = {"file_name": val_file, "formatting": "sharegpt",
                      "columns": {"messages": "messages"}, "tags": tags}
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    dist = Counter(m["_meta"]["n_answers"] for m in train_conv)
    manifest = {
        "source": str(args.input), "seed": args.seed,
        "n_train": len(train_conv), "n_val": len(val_conv),
        "train_answers_dist": dict(sorted(dist.items())),
        "audit": dict(total_warns),
        "char_len": {"p50": p(.5), "p90": p(.9), "p99": p(.99), "max": lens[-1]},
        "format_version": "xlam-fc-qwen-sft-v1",
    }
    (args.outdir / f"manifest{suffix}.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] -> {args.outdir}/{train_file}, {val_file}, dataset_info.json, manifest{suffix}.json")


if __name__ == "__main__":
    main()
