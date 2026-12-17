"""步骤 12：FastAPI 后端（最小三端点薄封装）。

设计原则：

1. 后端只做编排，**不重新拼接正文**——直接消费 `generate_answer()` 的 dict。
2. 业务拒答是正常结果：`HTTP 200 + refused=true`，不用 4xx/5xx。
3. 只暴露元数据；任何响应都不得回显 API Key 值、堆栈或患者内容。
4. `pipeline` 与 `llm_client` 均可注入，验收测试完全不需要索引、模型或 Key。

运行：

    .venv/Scripts/python.exe -m src.api.server --stub     # 证据感知桩，零费用
    .venv/Scripts/python.exe -m src.api.server            # 真实客户端（需 Key）
    .venv/Scripts/python.exe -m uvicorn src.api.server:app --port 8000
"""

import argparse
import sys
import time
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.config_loader import (
    PROJECT_ROOT,
    is_placeholder,
    load_config,
    load_secret,
)
from src.api import auth
from src.api.permissions import allowed_roles, resolve_role
from src.api.source_copy import copy_source
from src.generation.answer_generator import ANSWER_VERSION, generate_answer
from src.generation.evidence_stub import EvidenceAwareStub
from src.generation.llm_client import MissingAPIKeyError, is_stub_client
from src.generation.prompt_builder import OUTPUT_SCHEMA, PROMPT_VERSION, build_prompt
from src.generation.word_exporter import export_word
from src.retrieval.rerank import RERANK_VERSION

# Word 导出是当前唯一的匿名写盘接口。不引入登录态（制度问答仍免登录），
# 改为进程内按客户端 IP 计数：单个客户端在窗口期内最多导出 EXPORT_RATE_LIMIT 次，
# 缓解被反复调用刷满 output/ 的风险。状态挂在 app.state 上，每个应用实例独立。
EXPORT_RATE_LIMIT = 10
EXPORT_RATE_WINDOW_SECONDS = 60.0


def _check_export_rate(state: dict, client: str, now: float | None = None) -> None:
    """滑动窗口计数；超限抛 429。state 形如 {"ip": [时间戳, ...]}。"""
    current = time.time() if now is None else now
    hits = state.setdefault(client, [])
    cutoff = current - EXPORT_RATE_WINDOW_SECONDS
    # 原地裁剪，保留同一个 list 对象，避免 state 里的引用失效
    hits[:] = [stamp for stamp in hits if stamp > cutoff]
    if len(hits) >= EXPORT_RATE_LIMIT:
        raise HTTPException(status_code=429, detail="导出过于频繁，请稍后再试")
    hits.append(current)


REQUIRED_FILES = (
    "config/config.yaml",
    "metadata/document_ledger.csv",
    "data/processed/chunks/chunks.json",
    "data/index/faiss.index",
    "data/index/chunk_ids.json",
    "data/index/bm25_corpus.json",
    "data/index/index_meta.json",
    "src/web/index.html",
)

WEB_PAGE = PROJECT_ROOT / "src" / "web" / "index.html"


class AskRequest(BaseModel):
    """一问一答请求体；不提供会话记忆（按首期范围）。

    步骤 15 起**不含 role 字段**：角色由服务端固定，前端提交的角色一律忽略，
    避免自选角色绕过 visible_roles 过滤。旧前端若仍传 role，pydantic 会忽略它。
    """

    query: str = Field(..., min_length=1, max_length=500, description="查询问题")
    top_k: int | None = Field(None, ge=1, le=20, description="返回证据条数")
    include_history: bool = Field(False, description="是否包含废止版本")
    include_external: bool = Field(False, description="是否包含外院参考")


class ExportRequest(BaseModel):
    """Word 导出请求；markdown 来自前端编辑后的文本框。"""

    markdown: str = Field(
        ..., min_length=1, max_length=50000, description="人工确认后的 Markdown 正文"
    )
    confirmed: bool = Field(..., description="前端人工确认标记；后端会二次校验")
    query: str | None = Field(
        None, max_length=500, description="原查询，仅用于生成审计哈希"
    )


class SourceRequest(BaseModel):
    """源文件副本请求：前端只传 doc_id，绝不传路径；角色一律取服务端值。"""

    doc_id: str = Field(..., min_length=1, max_length=32, description="台账文档编号")


class LoginRequest(BaseModel):
    """登录请求：仅用户名与密码，角色绝不接收（由服务端账号文件决定）。"""

    username: str = Field(..., min_length=1, max_length=64, description="用户名")
    password: str = Field(..., min_length=1, max_length=256, description="密码")


def _identity_from_header(authorization: str | None) -> dict:
    """从 Authorization: Bearer <token> 解析身份；失败抛 401。

    这是数据通路的鉴权闸：制度问答 /api/ask 不经过它，保持免登录。
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="未登录或令牌格式错误")
    token = authorization[len("Bearer "):].strip()
    try:
        return auth.verify_token(token)
    except auth.InvalidTokenError as exc:
        raise HTTPException(status_code=401, detail="登录已失效，请重新登录") from exc
    except auth.AuthError as exc:
        raise HTTPException(status_code=503, detail="认证服务未就绪") from exc


def startup_check(config: dict | None = None) -> dict:
    """启动自检：索引、台账、模板、配置是否就位；密钥只报「是否配置」，不报值。"""
    cfg = config if config is not None else load_config()
    checks: dict[str, bool] = {}
    for rel in REQUIRED_FILES:
        checks[rel] = (PROJECT_ROOT / rel).is_file()
    template = cfg.get("generation", {}).get(
        "prompt_file", "config/prompts/answer_v1.txt"
    )
    checks[template] = (PROJECT_ROOT / template).is_file()
    errors = [name for name, ok in checks.items() if not ok]

    key_ready = not is_placeholder(load_secret("DEEPSEEK_API_KEY"))
    warnings = []
    if not key_ready:
        warnings.append(
            "DEEPSEEK_API_KEY 未配置，真实调用将返回 503；可用 --stub 联调"
        )
    return {
        "ok": not errors,
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "llm_key_configured": key_ready,
    }


def default_pipeline(
    query: str,
    *,
    role: str | None = None,
    top_k: int | None = None,
    include_history: bool = False,
    include_external: bool = False,
) -> dict:
    """默认编排：混合检索 → Rerank → Prompt 组装（全部本地，不产生费用）。

    `role` 由服务端传固定角色；即便被直接调用且未传角色，也会解析服务端
    默认角色兜底，绝不让空角色落到 `role_allowed()` 的「全部放行」分支。
    """
    from src.retrieval.hybrid_search import HybridSearcher
    from src.retrieval.pipeline import run_retrieval

    active_role = role or resolve_role()[0]
    # 步骤 17：先召回 recall_k 条，Rerank 后再截到 top_k 条；
    # 重排模型由 pipeline 做进程级缓存，避免每次请求重新加载 0.57GB。
    ranked = run_retrieval(
        query,
        searcher=HybridSearcher(),
        config=load_config(),
        role=active_role,
        top_k=top_k,
        include_history=include_history,
        include_external=include_external,
        use_rerank=True,
    )
    return build_prompt(ranked)


def create_app(
    *,
    llm_client=None,
    pipeline=None,
    config: dict | None = None,
    strict: bool = False,
) -> FastAPI:
    """应用工厂。注入桩 pipeline / 桩 llm_client 后，测试零依赖、零费用。"""
    cfg = config if config is not None else load_config()
    health = startup_check(cfg)
    if strict and health["errors"]:
        raise RuntimeError(
            "启动自检未通过，缺失文件：" + "、".join(health["errors"])
        )
    # 角色在应用创建时就固定下来；非法角色直接拒绝启动，绝不降级为「无角色」
    role, role_source = resolve_role(cfg)

    app = FastAPI(
        title="护理部查询 RAG 系统",
        version="0.1.0",
        description="精确查院内制度资料 + 带出处的总结文档（首期）",
    )
    app.state.config = cfg
    app.state.health = health
    app.state.current_role = role
    app.state.role_source = role_source
    app.state.llm_client = llm_client
    app.state.pipeline = pipeline or default_pipeline
    app.state.export_hits = {}
    if is_stub_client(llm_client):
        app.state.llm_mode = "stub"
    elif llm_client is not None:
        app.state.llm_mode = "injected"
    else:
        app.state.llm_mode = "real"

    origins = cfg.get("api", {}).get("cors_origins") or []
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )

    @app.get("/api/health", summary="启动自检结果")
    def health_endpoint() -> dict:
        return {
            "status": "ok" if health["ok"] else "degraded",
            "llm_mode": app.state.llm_mode,
            "llm_key_configured": health["llm_key_configured"],
            "current_role": app.state.current_role,
            "role_source": app.state.role_source,
            "checks": health["checks"],
            "errors": health["errors"],
            "warnings": health["warnings"],
        }

    @app.get("/api/meta", summary="版本与配置摘要（不含密钥）")
    def meta_endpoint() -> dict:
        return {
            "project": cfg.get("project", {}).get("name"),
            "prompt_version": PROMPT_VERSION,
            "answer_version": ANSWER_VERSION,
            "rerank_version": RERANK_VERSION,
            "embedding_model": cfg.get("embedding", {}).get("model"),
            "rerank_model": cfg.get("rerank", {}).get("model"),
            "llm_model": cfg.get("llm", {}).get("model"),
            "temperature": cfg.get("llm", {}).get("temperature"),
            "similarity_threshold": cfg.get("llm", {}).get(
                "similarity_threshold"
            ),
            "top_k": cfg.get("retrieval", {}).get("top_k"),
            "review_period_days": cfg.get("generation", {}).get(
                "review_period_days"
            ),
            "output_schema_required": list(OUTPUT_SCHEMA["required"]),
            "llm_mode": app.state.llm_mode,
            "web": cfg.get("web", {}),
            "current_role": app.state.current_role,
            "role_source": app.state.role_source,
            "allowed_roles": list(allowed_roles(cfg)),
            # 患者数据范围权限属于通路 A，留到通路 A 实施时落地，本步不搭空架子
            "patient_data_scope_control": "deferred_to_track_a",
        }

    @app.get("/", include_in_schema=False, summary="本机查询页面")
    def index_endpoint() -> FileResponse:
        if not WEB_PAGE.is_file():
            raise HTTPException(status_code=404, detail="前端页面缺失")
        return FileResponse(WEB_PAGE, media_type="text/html; charset=utf-8")

    @app.post("/api/ask", summary="一问一答查询")
    def ask_endpoint(request: AskRequest) -> dict:
        query = request.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="查询不能为空")
        try:
            bundle = app.state.pipeline(
                query,
                role=app.state.current_role,
                top_k=request.top_k,
                include_history=request.include_history,
                include_external=request.include_external,
            )
        except Exception as exc:
            # 不回显异常消息或堆栈，避免把内部路径/数据带进响应
            raise HTTPException(
                status_code=500, detail=f"检索链路异常：{type(exc).__name__}"
            ) from exc
        try:
            result = generate_answer(
                bundle, llm_client=app.state.llm_client, config=cfg
            )
            return {**result, "role_used": app.state.current_role}
        except MissingAPIKeyError:
            raise HTTPException(
                status_code=503,
                detail=(
                    "云端 API 未配置：请在 config/.env 填入真实 "
                    "DEEPSEEK_API_KEY，或以 --stub 模式启动"
                ),
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail=f"生成准入校验未通过：{exc}"
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"生成链路异常：{type(exc).__name__}"
            ) from exc

    @app.post("/api/export", summary="导出 Word 到 output/（需人工确认）")
    def export_endpoint(request: ExportRequest, http_request: Request) -> dict:
        client = http_request.client.host if http_request.client else "unknown"
        _check_export_rate(app.state.export_hits, client)
        # 后端二次校验：绕过页面直接调 API 也无法跳过人工确认
        if not request.confirmed:
            raise HTTPException(status_code=422, detail="导出前必须勾选人工确认")
        try:
            result = export_word(
                request.markdown,
                confirmed=True,
                query=request.query or "",
                config=cfg,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"导出失败：{type(exc).__name__}"
            ) from exc
        # 只返回相对路径，不回显绝对磁盘路径或审计明细
        return {
            "saved": True,
            "path": "output/" + result["filename"],
            "filename": result["filename"],
            "bytes": result["bytes"],
            "stripped_lines": result["stripped_lines"],
            "export_version": result["export_version"],
            "message": "已保存到项目 output/ 目录，请手动取用",
        }

    @app.post("/api/source", summary="复制源文件副本（白名单 + 角色复核）")
    def source_endpoint(request: SourceRequest):
        """按 doc_id 白名单复制源文件；绝不接收路径，角色取服务端固定值。"""
        try:
            result = copy_source(
                request.doc_id,
                role=app.state.current_role,
                config=cfg,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"源文件复制失败：{type(exc).__name__}"
            ) from exc
        return result

    @app.post("/api/login", summary="登录（签发令牌）")
    def login_endpoint(request: LoginRequest) -> dict:
        """校验账号密码并签发令牌；角色来自服务端账号文件，前端无法自选。"""
        try:
            token, role = auth.authenticate(request.username, request.password)
        except auth.InvalidCredentialsError as exc:
            raise HTTPException(status_code=401, detail="用户名或密码错误") from exc
        except auth.AuthError as exc:
            raise HTTPException(status_code=503, detail="认证服务未就绪") from exc
        # 只回传必要字段，绝不回传账号文件或密钥内容
        return {
            "token": token,
            "role": role,
            "display_name": request.username,
            "expires_in": auth.TOKEN_TTL_SECONDS,
            "can_read_data": auth.can_read_data(role),
        }

    @app.get("/api/me", summary="查询当前令牌身份（未登录返回空）")
    def me_endpoint(authorization: str | None = Header(default=None)) -> dict:
        """前端刷新页面时用令牌恢复身份；无令牌不算错误，返回 logged_in=false。"""
        if not authorization or not authorization.startswith("Bearer "):
            return {"logged_in": False, "role": None, "can_read_data": False}
        try:
            identity = _identity_from_header(authorization)
        except HTTPException:
            return {"logged_in": False, "role": None, "can_read_data": False}
        role = identity["role"]
        return {
            "logged_in": True,
            "username": identity["sub"],
            "role": role,
            "can_read_data": auth.can_read_data(role),
        }

    @app.get("/api/data/status", summary="数据通路门禁探针（仅主任/干事可访问）")
    def data_status_endpoint(authorization: str | None = Header(default=None)) -> dict:
        """验证登录与角色门禁是否生效。

        当前阶段 2/3 尚未开发，数据查询功能不可用；此端点仅作为门禁验收探针。
        护士长/临床护士即使登录也返回 403，证明「不能接触数据」在服务端生效。
        """
        identity = _identity_from_header(authorization)
        role = identity["role"]
        if not auth.can_read_data(role):
            raise HTTPException(status_code=403, detail="当前角色无权访问病人数据")
        return {
            "allowed": True,
            "role": role,
            "username": identity["sub"],
            "feature": "data_query",
            "available": False,  # 阶段 2/3 完成后改为 True
            "message": "身份与权限校验通过；数据查询功能待患者数据导入后启用",
        }

    return app


app = create_app()


def make_llm_client(stub: bool = False):
    """按启动模式构造客户端；`--stub` 必须用证据感知桩。

    单独抽成函数是为了可测：`--stub` 用错桩会静默退化成「几乎问不出答案」，
    而启动 uvicorn 的 main() 不便在单元测试里断言，故在此加一道回归锁。
    """
    return EvidenceAwareStub() if stub else None


def main() -> None:
    parser = argparse.ArgumentParser(description="步骤 12：FastAPI 后端")
    parser.add_argument(
        "--stub",
        action="store_true",
        help="注入证据感知桩客户端（动态引用本次证据），零联网、零费用联调",
    )
    parser.add_argument("--host", help="监听地址，默认取 config")
    parser.add_argument("--port", type=int, help="端口，默认取 config")
    parser.add_argument(
        "--no-strict", action="store_true", help="自检缺文件时不阻断启动"
    )
    args = parser.parse_args()

    cfg = load_config()
    acfg = cfg.get("api", {})
    strict = bool(acfg.get("strict_startup", True)) and not args.no_strict
    # 步骤 17：--stub 必须用证据感知桩。旧 StubLLM 固定引用 D-0088-C007，
    # 在「召回 10 → 重排 → 截 5」链路下有 11/15 道制度题被误判为幻觉并拒答。
    client = make_llm_client(args.stub)
    try:
        instance = create_app(llm_client=client, config=cfg, strict=strict)
    except RuntimeError as exc:
        print(f"[启动失败] {exc}")
        sys.exit(1)

    import uvicorn

    uvicorn.run(
        instance,
        host=args.host or acfg.get("host", "127.0.0.1"),
        port=args.port or int(acfg.get("port", 8000)),
    )


if __name__ == "__main__":
    main()
