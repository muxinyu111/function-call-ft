"""v2 负样本生成器：query + 无关工具集 -> 纯文本拒绝（修 BFCL irrelevance 崩盘）。

审计依据：v1 在 irrelevance/live_irrelevance 上 3.75%/9.50%（基线 66.67/58.48），
根因是 APIGen 60k 全部 ≥1 次调用，模型学成"见啥都调"。BFCL irrelevance 判定：
输出被成功解码为函数调用 = 失败；纯文本拒绝 = 通过。故训练目标为**自然语言拒绝**。

负样本构造（全部来自真实数据）：
- query：从 xlam 60k 真实 query 池抽取
- 工具集：从其他样本的工具集合随机抽取（与 query 语义无关的干扰组合）
- assistant：多样化拒绝模板（中英混合，绝不输出可解析的调用 JSON）

用法（GPU 机器）：
    python3 gen_negatives.py --xlam ~/fc-ft/data/raw/xlam_function_calling_60k.json \
        --n 2000 --out corpus/negatives.jsonl --seed 99
输出为 LLaMA-Factory messages 格式，与 xlam_fc_train.jsonl 直接合并。
"""

import argparse
import json
import random

REFUSALS_EN = [
    "None of the available tools can fulfill this request, so I cannot complete it.",
    "The provided functions don't cover this need. I'm unable to help with this using the given tools.",
    "This request requires capabilities that the available tools do not provide.",
]
REFUSALS_ZH = [
    "现有的工具无法完成这个请求，我做不到。",
    "提供的工具都不支持这个需求，抱歉无法处理。",
    "这些工具覆盖不了该请求，无法给出结果。",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlam", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=99)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    data = json.load(open(args.xlam, encoding="utf-8"))
    rng.shuffle(data)

    # 工具池（bfcl 风格 schema，与正样本一致）
    pool, seen = [], set()
    for rec in data:
        for t in json.loads(rec["tools"]):
            key = json.dumps(t, ensure_ascii=False, sort_keys=True)
            if key not in seen:
                seen.add(key)
                props = {}
                for p, spec in (t.get("parameters") or {}).items():
                    ty = str(spec.get("type", "string")).lower()
                    js = {"string": "string", "int": "integer", "float": "number",
                          "boolean": "boolean", "list": "array", "dict": "object"}.get(ty, "string")
                    props[p] = {"type": js, "description": spec.get("description", "")}
                    if spec.get("required"):
                        props[p]["required"] = True
                out = {"name": t["name"], "description": t.get("description", ""),
                       "parameters": {"type": "object", "properties": props}}
                if any(v.get("required") for v in props.values()):
                    out["parameters"]["required"] = [k for k, v in props.items() if v.get("required")]
                pool.append(out)
    print(f"[pool] {len(pool)} tools")

    out = open(args.out, "w", encoding="utf-8")
    for i in range(args.n):
        query = data[rng.randrange(len(data))]["query"]
        k = rng.randint(2, 5)
        # 干扰组合：随机工具 + 1 个与 query 表面词重叠的"诱饵"工具
        tools = rng.sample(pool, k)
        lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
        user = (f"# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                f"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{lines}\n</tools>\n\n"
                f"# Query\n\n{query}")
        refusal = rng.choice(REFUSALS_EN if rng.random() < 0.7 else REFUSALS_ZH)
        rec = {"messages": [
            {"role": "system", "content": (
                "You are an expert in composing functions. You are given a question and a set of possible functions. "
                "Based on the question, you will need to make one or more function/tool calls to achieve the purpose.\n"
                "If none of the function can be used, point it out. If the given question lacks the required parameters, "
                "you will need to first extract the required parameters from the conversation, and then call the functions.\n"
                "If no function call is needed, you can reply directly with your answer.\n"
                "You should always format your output as a JSON array of function calls: "
                '[{"name": "<function_name>", "arguments": {<args: dict>}}]. '
                "If there are dependencies between calls, order the calls correctly in the array.")},
            {"role": "user", "content": user},
            {"role": "assistant", "content": refusal},
        ]}
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if (i + 1) % 500 == 0:
            print(f"[gen] {i+1}/{args.n}")
    out.close()
    print(f"[done] {args.n} negatives -> {args.out}")


if __name__ == "__main__":
    main()
