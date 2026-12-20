"""LangSmith 观测（可选）：有 Key 就上报，没 Key 时零开销 no-op。

【为什么存在】研报问答/rag 流水线线上只能看到最终答案，看不到走了 FAQ/缓存还是检索、
  检索了几条、生成花了多少 token、embedding/LLM 哪一步慢。这里提供统一埋点入口。
【设计约束】
  - 没配置 LANGSMITH_API_KEY 时不导入 langsmith、不发任何网络请求
  - 观测只是旁路：任何上报异常都吞掉，绝不影响业务返回
  - 脱敏：不记录任何 API Key；文本默认裁剪到 LANGSMITH_MAX_TEXT 字；
    LANGSMITH_CAPTURE_TEXT=0 时只记录元数据，不记录问题/回答/上下文正文
  - 手动创建 RunTree 而非装饰器：retrieve/generate 都是动态调用，需要按需埋点
【环境变量】
  LANGSMITH_API_KEY（或 LANGCHAIN_API_KEY）  必填，留空即关闭
  LANGSMITH_PROJECT                           项目名，默认 qframe-agent（与 qframe 共用）
  LANGSMITH_ENDPOINT                          自定义端点（默认官方）
  LANGSMITH_CAPTURE_TEXT                      1/0，是否记录正文，默认 1
  LANGSMITH_MAX_TEXT                          单字段最大字符数，默认 2000
  LANGSMITH_TRACING                           0/false 可显式关闭（默认开启）
【使用方法】
  from rag_agent import observability as obs
  with obs.observe("rag.pipeline", run_type="chain", inputs={"query": q}) as span:
      ans = work()
      span.update(outputs={"answer": ans.answer}, metadata={"path": ans.source})
"""

from __future__ import annotations

import contextvars
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
KEY_NAMES = ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
DEFAULT_PROJECT = "qframe-agent"

_current: contextvars.ContextVar[Any] = contextvars.ContextVar("rag_ls_current", default=None)
_client = None
_initialized = False


def _dotenv(name: str) -> str:
    """【功能】从仓库根目录 .env 读一个键（运行时环境变量没配时的本地兜底；兼容 export 前缀）"""
    env = ROOT / ".env"
    if not env.exists():
        return ""
    try:
        found = ""
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            k, v = line.split("=", 1)
            if k.strip() == name:
                found = v.strip().strip('"').strip("'")
        return found
    except OSError:
        return ""


def _get(name: str, default: str = "") -> str:
    v = os.environ.get(name)
    if v is not None and v.strip() != "":
        return v
    dot = _dotenv(name)
    return dot if dot else default


def key() -> str:
    """【功能】读取 LangSmith API Key（环境变量优先，其次 .env）；不落日志"""
    for n in KEY_NAMES:
        v = _get(n).strip()
        if v:
            return v
    return ""


def project() -> str:
    """【功能】LangSmith 项目名；与 qframe 默认同一个项目方便串联查看"""
    return _get("LANGSMITH_PROJECT").strip() or DEFAULT_PROJECT


def _flag(name: str, default: bool = True) -> bool:
    raw = _get(name).strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "off", "no")


def capture_text() -> bool:
    return _flag("LANGSMITH_CAPTURE_TEXT", True)


def enabled() -> bool:
    """【功能】是否启用上报：有 Key 且未被显式关闭"""
    if not _flag("LANGSMITH_TRACING", True):
        return False
    return bool(key())


def get_client():
    """【功能】懒加载 LangSmith Client；未启用或 SDK 缺失/初始化失败时返回 None"""
    global _client, _initialized
    if _initialized:
        return _client
    _initialized = True
    _client = None
    if not enabled():
        return None
    try:
        from langsmith import Client
    except ImportError:
        logger.warning("已配置 LANGSMITH_API_KEY 但未安装 langsmith，观测关闭")
        return None
    try:
        _client = Client(api_key=key())
    except Exception:  # noqa: BLE001 观测失败不能拖垮主流程
        logger.exception("LangSmith 客户端初始化失败，观测关闭")
        _client = None
    return _client


def reset_client() -> None:
    """【功能】清除缓存的 Client（测试/配置变更后使用）"""
    global _client, _initialized
    _client = None
    _initialized = False


def flush() -> None:
    """【功能】把队列里未发完的 run 刷出去（服务关停/短进程退出前可调用）"""
    client = get_client()
    if client is None:
        return
    try:
        client.flush()
    except Exception:  # noqa: BLE001
        logger.debug("LangSmith flush 失败", exc_info=True)


def status() -> dict:
    """【功能】给健康检查用的状态（不含 Key）"""
    configured = enabled()
    client = get_client() if configured else None
    return {
        "enabled": client is not None,
        "configured": configured,
        "project": project() if configured else None,
        "capture_text": capture_text(),
    }


def _max_len() -> int:
    try:
        return max(50, int(_get("LANGSMITH_MAX_TEXT", "2000")))
    except ValueError:
        return 2000


def clip(value: Any, *, depth: int = 0) -> Any:
    """【功能】递归裁剪任意结构：限制字符串长度、列表/字典条目数与嵌套深度"""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    limit = _max_len()
    if isinstance(value, str):
        if len(value) <= limit:
            return value
        return value[:limit] + f"…(+{len(value) - limit})"
    if depth >= 4:
        return str(value)[:limit]
    if isinstance(value, dict):
        items = list(value.items())[:40]
        out = {str(k): clip(v, depth=depth + 1) for k, v in items}
        if len(value) > 40:
            out["_more"] = len(value) - 40
        return out
    if isinstance(value, (list, tuple, set)):
        vals = list(value)
        out = [clip(v, depth=depth + 1) for v in vals[:50]]
        if len(vals) > 50:
            out.append(f"…(+{len(vals) - 50})")
        return out
    return clip(str(value), depth=depth + 1)


def redact(value: Any) -> Any:
    """【功能】按正文采集开关决定是否记录内容：关闭时返回 None（不上报正文）"""
    if not capture_text() or value is None:
        return None
    return clip(value)


def _usage_dict(usage: Any) -> dict[str, int]:
    if isinstance(usage, dict):
        return usage
    for attr in ("model_dump", "dict"):
        fn = getattr(usage, attr, None)
        if callable(fn):
            try:
                d = fn()
                if isinstance(d, dict):
                    return d
            except Exception:  # noqa: BLE001
                pass
    out: dict[str, int] = {}
    for k in ("prompt_tokens", "completion_tokens", "total_tokens", "input_tokens",
              "output_tokens", "total"):
        v = getattr(usage, k, None)
        if v is not None:
            out[k] = v
    return out


def usage_of(usage: Any) -> dict[str, int] | None:
    """【功能】把 OpenAI/兼容接口的 usage 归一成 tokens 统计（input/output/total）"""
    if usage is None:
        return None
    raw = _usage_dict(usage)
    if not raw:
        return None

    def pick(*names: str):
        for n in names:
            v = raw.get(n)
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                return int(v)
        return None

    inp = pick("prompt_tokens", "input_tokens", "input")
    out = pick("completion_tokens", "output_tokens", "output")
    total = pick("total_tokens", "total")
    res: dict[str, int] = {}
    if inp is not None:
        res["input"] = inp
    if out is not None:
        res["output"] = out
    if total is not None:
        res["total"] = total
    elif inp is not None and out is not None:
        res["total"] = inp + out
    return res or None


class _Handle:
    """【功能】观测句柄：未启用时所有方法都是空操作，调用方无需分支判断"""

    __slots__ = ("run", "outputs")

    def __init__(self, run=None):
        self.run = run
        self.outputs: dict[str, Any] = {}

    def update(self, *, outputs: dict | None = None, metadata: dict | None = None,
               error: str | None = None, tags: list[str] | None = None) -> None:
        if self.run is None:
            return
        try:
            if outputs:
                prep = redact(outputs)
                if isinstance(prep, dict):
                    self.outputs.update(prep)
            if metadata:
                self.run.add_metadata(clip(metadata))
            if error:
                self.run.error = str(error)[:2000]
            if tags:
                self.run.add_tags(tags)
        except Exception:  # noqa: BLE001
            logger.debug("LangSmith 观测更新失败", exc_info=True)


@contextmanager
def observe(name: str, *, run_type: str = "chain", inputs: dict | None = None,
            outputs: dict | None = None, metadata: dict | None = None,
            tags: list[str] | None = None, user_id: str | None = None,
            session_id: str | None = None):
    """
    【功能】创建一个 LangSmith run（当前上下文已有父 run 时自动挂为子 run），退出时上报
    【参数】
      name: LangSmith 里显示的名字，如 rag.pipeline / rag.retrieve / rag.generate
      run_type: chain / llm / tool / retriever / parser / embedding 等
      inputs/outputs: 业务输入输出（受 LANGSMITH_CAPTURE_TEXT 控制；默认裁剪）
      metadata: 轻量元数据（计数/来源/耗时/模型名等，不受正文开关影响）
      user_id/session_id: 会写进 metadata（来自上游 qframe 的哈希用户引用）
    """
    client = get_client()
    if client is None:
        yield _Handle()
        return

    run = None
    token = None
    try:
        from langsmith import RunTree

        meta = dict(clip(metadata or {}))
        if user_id:
            meta["user_id"] = user_id
        if session_id:
            meta["session_id"] = session_id
        extra = {"metadata": meta} if meta else {}
        prep_in = redact(inputs) if inputs is not None else {}
        if prep_in is None:
            ins = {}
        elif isinstance(prep_in, dict):
            ins = prep_in
        else:
            ins = {"value": prep_in}
        prep_out = redact(outputs) if outputs else None
        out0 = prep_out if isinstance(prep_out, dict) else None
        parent = _current.get()
        if parent is not None:
            run = parent.create_child(name=name, run_type=run_type, inputs=ins,
                                      tags=tags, extra=extra)
        else:
            run = RunTree(name=name, run_type=run_type, inputs=ins, outputs=out0,
                          tags=tags, extra=extra, client=client, project_name=project())
        run.post()
        token = _current.set(run)
    except Exception:  # noqa: BLE001 观测启动失败时安静降级
        logger.debug("LangSmith run 创建失败", exc_info=True)
        yield _Handle()
        return

    handle = _Handle(run)
    try:
        yield handle
    except BaseException as exc:
        try:
            run.error = f"{type(exc).__name__}: {exc}"[:2000]
            run.end(outputs=handle.outputs or None)
            run.patch()
        except Exception:  # noqa: BLE001
            logger.debug("LangSmith 异常上报失败", exc_info=True)
        finally:
            if token is not None:
                _current.reset(token)
        raise
    else:
        try:
            if outputs:
                prep = redact(outputs)
                if isinstance(prep, dict):
                    handle.outputs.update(prep)
            run.end(outputs=handle.outputs or None)
            run.patch()
        except Exception:  # noqa: BLE001
            logger.debug("LangSmith run 上报失败", exc_info=True)
        finally:
            if token is not None:
                _current.reset(token)
