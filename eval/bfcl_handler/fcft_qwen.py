import json

from bfcl_eval.model_handler.local_inference.fcft_xlam_format import (
    SYSTEM_PROMPT,
    USER_TEMPLATE,
)
from bfcl_eval.model_handler.local_inference.salesforce_qwen import SalesforceQwenHandler
from overrides import override


class FcFtQwenHandler(SalesforceQwenHandler):
    """fc-ft 项目微调模型专用 handler（gorilla@6ea5797 实测编写）。

    与 SalesforceQwenHandler 的唯一差异是 _format_prompt：
    prompt 与训练格式（fc-ft/scripts/xlam_format.py，快照 = 本目录
    fcft_xlam_format.py，逐字节一致）完全对齐，消除训练/评测格式差。
    输出契约相同（裸 JSON 数组 [{"name","arguments"}]），decode_ast /
    decode_execute 直接继承，无需改动。
    """

    @override
    def _format_prompt(self, messages, function):
        # BFCL 单轮评测：取最后一条 user 消息作为 query
        query = next(
            (m["content"].strip() for m in reversed(messages) if m["role"] == "user"),
            "",
        )
        # function docs 已是 {name, description, parameters(JSON Schema)} 扁平结构，
        # 与训练侧 xlam_tools_to_bfcl_style 的产物同构；每工具压单行，与训练渲染一致
        user_text = USER_TEMPLATE.format(
            tools="\n".join(json.dumps(f, ensure_ascii=False) for f in function),
            query=query,
        )
        return (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_text}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    @override
    def _pre_query_processing_prompting(self, test_entry: dict) -> dict:
        # 覆盖 BFCL 默认 system prompt 注入；训练时用的是我们自己的 SYSTEM_PROMPT
        # 注意：overrides 库强制类型注解兼容，父类签名是 (test_entry: dict) -> dict
        return {"message": [], "function": test_entry["function"]}
