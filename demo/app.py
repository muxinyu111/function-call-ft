"""函数调用 Gradio Demo：加载 LoRA 合并后的完整模型，输入 query + 工具列表 -> 输出调用 JSON。

本地运行：  python demo/app.py            （先 merge 出 models/qwen2.5-1.5b-fc-merged）
魔搭创空间：把 demo/ 目录内容作为 Space 仓库根，并把 scripts/xlam_format.py 拷进 demo/
            （见下方 sys.path 注释）；模型用 FC_MODEL_PATH 指向 Space 内的模型目录。
模型输出为裸 JSON 数组 [{"name", "arguments"}]，与 BFCL 评测/训练格式一致。
"""
import json
import os
import sys
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---- 复用训练/评测共用的格式定义（唯一事实来源 scripts/xlam_format.py）----
# 本地运行：把项目根下 scripts/ 加入 sys.path（第二行生效）；
# 部署到创空间：把 scripts/xlam_format.py 拷到 demo/ 目录与本文件同级（第一行生效）。
_DEMO_DIR = Path(__file__).resolve().parent
for _p in (_DEMO_DIR, _DEMO_DIR.parent / "scripts"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from xlam_format import SYSTEM_PROMPT, build_user_message, xlam_tools_to_bfcl_style  # noqa: E402

MODEL_PATH = os.environ.get("FC_MODEL_PATH", "models/qwen2.5-1.5b-fc-merged")
MAX_NEW_TOKENS = 512

_TOKENIZER, _MODEL = None, None


def get_model():
    """懒加载，避免 import 阶段占显存（创空间 CPU 构建也能通过）。"""
    global _TOKENIZER, _MODEL
    if _MODEL is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_PATH)
        _MODEL = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, torch_dtype=torch.bfloat16, device_map="auto")
        _MODEL.eval()
    return _TOKENIZER, _MODEL


# 预填的两个示例工具（可编辑；xlam 扁平格式或标准 JSON Schema 都能吃，统一走转换）
EXAMPLE_TOOLS = [
    {
        "name": "get_current_weather",
        "description": "Get the current weather in a given location.",
        "parameters": {
            "location": {"type": "string", "description": "City name, e.g. 'Beijing'.", "required": True},
            "unit": {"type": "string", "description": "Temperature unit: celsius or fahrenheit.", "required": False},
        },
    },
    {
        "name": "search_flights",
        "description": "Search one-way flights between two cities on a given date.",
        "parameters": {
            "origin": {"type": "string", "description": "Departure city.", "required": True},
            "destination": {"type": "string", "description": "Arrival city.", "required": True},
            "date": {"type": "string", "description": "Date in YYYY-MM-DD.", "required": True},
        },
    },
]
DEFAULT_TOOLS_TEXT = json.dumps(EXAMPLE_TOOLS, ensure_ascii=False, indent=2)


def respond(query: str, tools_json: str):
    """返回 (模型原始输出, 解析表格, 报错信息)，表格行 = [name, arguments(JSON 字符串)]。"""
    try:
        tools = json.loads(tools_json)
        if not isinstance(tools, list) or not tools:
            raise ValueError("工具列表必须是 JSON 数组且非空")
    except (json.JSONDecodeError, ValueError) as e:
        return "", [], f"工具列表 JSON 不合法: {e}"

    tokenizer, model = get_model()
    user_text = build_user_message(query, xlam_tools_to_bfcl_style(tools))
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    # temperature=0.001 / top_p=1：对齐 BFCL 论文的评测解码设置（近似贪心）
    with torch.no_grad():
        output_ids = model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=True,
            temperature=0.001, top_p=1.0, pad_token_id=tokenizer.eos_token_id)
    raw = tokenizer.decode(output_ids[0][inputs.input_ids.shape[1]:],
                           skip_special_tokens=True).strip()
    try:
        calls = json.loads(raw)
        table = [[c.get("name", ""), json.dumps(c.get("arguments", {}), ensure_ascii=False)]
                 for c in (calls if isinstance(calls, list) else [calls])]
        return raw, table, ""
    except (json.JSONDecodeError, AttributeError) as e:
        return raw, [], f"输出不是合法 JSON 数组: {e}"


with gr.Blocks(title="xLAM-FC 工具调用 Demo") as demo:
    gr.Markdown("## 函数调用 Demo（Qwen2.5 + APIGen LoRA SFT）\n"
                "模型输出裸 JSON 数组，格式与训练/BFCL 评测一致；改左侧工具列表或 Query 试试。")
    with gr.Row():
        with gr.Column():
            query_in = gr.Textbox(label="用户 Query",
                                  value="What's the weather like in Paris right now, in celsius?")
            tools_in = gr.Textbox(label="工具列表（JSON 数组，可编辑）",
                                  value=DEFAULT_TOOLS_TEXT, lines=14)
            btn = gr.Button("生成", variant="primary")
        with gr.Column():
            raw_out = gr.Textbox(label="模型原始输出", lines=3)
            table_out = gr.Dataframe(headers=["name", "arguments"],
                                     label="解析后的调用", wrap=True)
            err_out = gr.Textbox(label="解析报错", lines=2)
    btn.click(respond, [query_in, tools_in], [raw_out, table_out, err_out])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("FC_PORT", "7860")))
