"""BFCL 自定义 handler 骨架：让评测 prompt 与 SFT 训练格式逐字节一致（两阶段评测的 Phase 2）。

【两阶段评测策略】
Phase 1（快速拿分，先做）：直接用 BFCL 官方 Qwen handler + --local-model-path 测合并后模型。
    官方 handler 走 Qwen 原生 chat template 与 <tool_call> 约定，和我们的训练格式不完全一致，
    分数会低估微调收益，但零适配成本，先把"基座 vs 微调"的对比分数拿到手。
    命令：bash eval/run_bfcl.sh Qwen2.5-1.5B-Instruct models/qwen2.5-1.5b-fc-merged
Phase 2（格式对齐，再做）：用本 handler，把 system/user prompt 替换为 scripts/xlam_format.py
    里的 SYSTEM_PROMPT + build_user_message（训练用的同一份代码，保证逐字节一致），
    decode 按训练输出约定（裸 JSON 数组）解析 —— 与训练分布对齐，对比才公平。

【版本适配：两处 TODO，上 GPU 机器装好后按实际安装版本修改】
BFCL v3 的 import 前缀是 bfcl，v4 起改名为 bfcl_eval，基类路径与注册方式随版本变化：
    TODO(适配点 1)：下面基类 import 的模块路径。先定位包目录：
        python -c "import bfcl_eval, pathlib; print(pathlib.Path(bfcl_eval.__file__).parent)"
    再 `find <包目录>/model_handler -name '*.py' | xargs grep -l "class OSSHandler"` 确认位置。
    TODO(适配点 2)：handler 注册方式。v3 需把本文件放进 bfcl 的 model_handler 包内并在
        constants/model_config.py 给新模型名指到本 handler（可用 eval/patch_model_config.py
        辅助改 model_config）；v4 用 bfcl_eval 包内同样的思路。改完用 `bfcl models` 验证注册生效。
"""

import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# 复用训练侧格式定义（唯一事实来源 scripts/xlam_format.py）
# 本地仓库运行：把 <项目根>/scripts 加入 sys.path；
# 单独部署/拷贝：把 scripts/xlam_format.py 拷到本文件同目录（下面两个 path 都会尝试）。
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parents[1] / "scripts"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from xlam_format import SYSTEM_PROMPT, build_user_message  # noqa: E402

# TODO(适配点 1)：v3 (bfcl.*) / v4 (bfcl_eval.*) 基类 import 路径按安装版本二选一：
#   v3: from bfcl.model_handler.oss_model.oss_handler import OSSHandler
#   v4: from bfcl_eval.model_handler.oss_model.oss_handler import OSSHandler
try:
    from bfcl.model_handler.oss_model.oss_handler import OSSHandler
except ImportError:
    try:
        from bfcl_eval.model_handler.oss_model.oss_handler import OSSHandler
    except ImportError:
        OSSHandler = None  # 本机未装 BFCL 时允许静态检查/导入本文件不报错


def build_prompt(query: str, tools: list) -> tuple:
    """BFCL 的 function docs（已是标准 JSON Schema）-> 训练同款 (system, user) 文本。

    BFCL 数据里的 tools 与我们转换后的格式同构（name/description/parameters），
    所以这里直接拼，不需要再过 xlam_tools_to_bfcl_style 转换。
    """
    return SYSTEM_PROMPT, build_user_message(query, tools)


def decode_answer(resp: str) -> list:
    """模型输出（裸 JSON 数组字符串）-> [(name, arguments), ...]，对齐训练时 format_answer 的约定。

    解析失败直接抛异常，由 BFCL 记为无效输出（等价于该条判错），不做静默兜底。
    """
    calls = json.loads(resp)
    if isinstance(calls, dict):  # 容错：单调用时模型可能输出对象而非数组
        calls = [calls]
    return [(c["name"], c.get("arguments", {})) for c in calls]


if OSSHandler is not None:

    class XlamFcHandler(OSSHandler):
        """把 prompt 构建与 decode 换成训练格式；方法名/签名以安装版本的基类源码为准。"""

        def decode(self, resp, has_tool_call=False, **kwargs):
            """训练输出是裸 JSON 数组（没有 <tool_call> 标签），按训练约定直接解码。
            返回值形状以安装版本基类约定为准（v3/v4 有差异，见文件头 TODO(适配点 1)）。"""
            return decode_answer(resp)

        # TODO(适配点 2)：prompt 注入点。v3 里 OSSHandler 在 prefill_prompt / construct_prompt
        # 阶段拼 prompt，v4 里走 _prompt + apply_chat_template —— 覆写对应钩子，用
        # build_prompt() 返回的 (system, user) 替换默认的 system+tools 注入，只改文本内容、
        # 保留基类其余逻辑（截断、stop token、kv cache 等）。动手前先读基类源码确认钩子名：
        #   v3 示例形状：def prefill_prompt(self, query, tools, ...) -> list[dict]
        #   v4 示例形状：def _prompt(self, inference_data, ...) / apply_chat_template 前的钩子
        # 参考实现（伪代码，按实际签名落地）：
        #   system, user = build_prompt(query, tools_json_str)
        #   return [{"role": "system", "content": system},
        #           {"role": "user", "content": user}]
