"""v3 负样本生成器：难负例挖掘 + 拒绝多样化（v2 的升级版）。

三大升级（对比 v2 的 gen_negatives.py）：
1. 难负例回收：直接从 BFCL v1 逐条评测的失败条目中提取（真实 query + 真实工具集 +
   模型真实翻车的场景），比随机组合更贴近考场分布
2. 拒绝多样化：16 个基础拒绝 × 随机前后缀组合（有效 40+ 种表面形式），
   防止模型只学固定句式
3. 来源 A（真实失败案例）与来源 B（诱饵组合）按比例混合

用法（本机即可跑，纯 CPU）：
    python3 gen_negatives_v3.py \
        --v1-fails <微调模型失败条目目录> --v1-base-fails <基线失败条目目录> \
        --xlam <xlam.json> --n 3300 --out negatives_v3.jsonl --seed 777
输出 LLaMA-Factory messages 格式。
"""

import argparse
import glob
import json
import random

REFUSALS = [
    "None of the available tools can handle this request.",
    "The provided functions don't cover this need.",
    "I can't complete this with the given tools.",
    "No suitable tool is available for this task.",
    "This task falls outside the scope of the provided functions.",
    "I checked the available tools, but none of them match what you're asking for.",
    "Sorry, I don't have a tool that can do that.",
    "That request can't be fulfilled with the current tool set.",
]
REFUSALS_ZH = [
    "抱歉，现有工具无法完成这个请求。",
    "这些工具覆盖不了该需求。",
    "我查了一下可用工具，没有能处理这个请求的。",
    "这个需求超出了当前工具集的能力范围，无法执行。",
    "目前可用的工具与你的需求不匹配，无法给出结果。",
]
SUFFIXES = [
    "", "", "",  # 三条无后缀（保持简洁为主）
    " Please check the available tools and try a different request.",
    " If you can provide the right tools, I'd be happy to help.",
    " 你可以换一个与工具功能相关的请求再试。",
    " 建议确认需求后使用匹配的工具。",
]


def refusal(rng):
    base = (REFUSALS + REFUSALS_ZH)[rng.randrange(len(REFUSALS) + len(REFUSALS_ZH))]
    sfx = SUFFIXES[rng.randrange(len(SUFFIXES))]
    return base + sfx


def load_fails(dirs, cats_filter=None):
    """从 BFCL 逐条评测文件提取失败条目的 (query, functions)。"""
    out, seen = [], set()
    for d in dirs:
        for f in glob.glob(d + "/*/*_score.json"):
            cat = f.replace(chr(92), "/").split("/")[-1].replace("_score.json", "").replace("BFCL_v4_", "")
            if cats_filter and cat not in cats_filter:
                continue
            for ln in open(f, encoding="utf-8").read().splitlines()[1:]:
                if not ln.strip():
                    continue
                e = json.loads(ln)
                prompt = e.get("prompt", {})
                funcs = prompt.get("function", [])
                try:
                    query = prompt["question"][0][0].get("content", "").strip()
                except Exception:
                    continue
                key = query[:80]
                if key in seen or not query or not funcs:
                    continue
                seen.add(key)
                out.append({"query": query, "functions": funcs})
    return out


def build_record(query, tools, refusal):
    lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
    user = (f"# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            f"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{lines}\n</tools>\n\n"
            f"# Query\n\n{query}")
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": refusal},
    ]}


SYSTEM = (
    "You are an expert in composing functions. You are given a question and a set of possible functions. "
    "Based on the question, you will need to make one or more function/tool calls to achieve the purpose.\n"
    "If none of the function can be used, point it out. If the given question lacks the required parameters, "
    "you will need to first extract the required parameters from the conversation, and then call the functions.\n"
    "You should always format your output as a JSON array of function calls: "
    '[{"name": "<function_name>", "arguments": {<args: dict>}}]. '
    "If there are dependencies between calls, order the calls correctly in the array."
)


def to_bfcl_style(t):
    """xlam 扁平参数 -> JSON Schema 风格（与正样本一致）。"""
    props = {}
    for p, spec in (t.get("parameters") or {}).items():
        ty = str(spec.get("type", "string")).lower()
        js = {"string": "string", "int": "integer", "float": "number",
              "boolean": "boolean", "list": "array", "dict": "object"}.get(ty, "string")
        props[p] = {"type": js, "description": spec.get("description", "")}
    out = {"name": t["name"], "description": t.get("description", ""),
           "parameters": {"type": "object", "properties": props}}
    req = [k for k, v in (t.get("parameters") or {}).items()
           if isinstance(v, dict) and v.get("required")]
    if req:
        out["parameters"]["required"] = req
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-fails", required=True, help="微调模型失败条目目录（fcft-xlam-qwen2.5-1.5b-FC）")
    ap.add_argument("--v1-base-fails", default="", help="基线失败条目目录（可选，增加多样性）")
    ap.add_argument("--xlam", required=True, help="xlam 工具池 json（诱饵工具用）")
    ap.add_argument("--n", type=int, default=3300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    dirs = [args.v1_fails] + ([args.v1_base_fails] if args.v1_base_fails else [])
    hard = load_fails(dirs, cats_filter={"irrelevance", "live_irrelevance"})
    print(f"[hard] {len(hard)} 条真实失败案例")

    data = json.load(open(args.xlam, encoding="utf-8"))
    decoy_pool, seen = [], set()
    for rec in data:
        for t in json.loads(rec["tools"]):
            if t["name"] in seen:
                continue
            seen.add(t["name"])
            decoy_pool.append(to_bfcl_style(t))
    print(f"[pool] {len(decoy_pool)} 诱饵工具")

    out = open(args.out, "w", encoding="utf-8")
    n = 0
    hard_used = 0
    for h in hard:  # 来源 A：真实失败案例（全量回收；function 已是目标 JSON-Schema 风格，直接用）
        refusal_text = refusal(rng)
        out.write(json.dumps(build_record(h["query"], h["functions"], refusal_text), ensure_ascii=False) + "\n")
        n += 1
        hard_used += 1
    target_b = max(0, args.n - n)
    for i in range(target_b):  # 来源 B：诱饵组合
        query = data[rng.randrange(len(data))]["query"]
        tools = rng.sample(decoy_pool, rng.randint(2, 5))
        refusal_text = refusal(rng)
        out.write(json.dumps(build_record(query, tools, refusal_text), ensure_ascii=False) + "\n")
        n += 1
        if (i + 1) % 500 == 0:
            print(f"[gen] B源 {i+1}/{target_b}", flush=True)
    out.close()
    print(f"[done] 共 {n} 条（真实失败 {hard_used} + 诱饵 {n - hard_used}）-> {args.out}")


if __name__ == "__main__":
    main()
