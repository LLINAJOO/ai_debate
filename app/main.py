import json
import logging
import time
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse

from app.config import get_settings
from app.llm import LLMClient, LLMError, LLMValidationError
from app.orchestrator import debate_events, run_debate
from app.roles import DISCUSSION_ORDER, JUDGE, ROLES
from app.retriever import BM25Retriever
from app.schemas import DebateRequest, DebateResponse, JudgeSGR, RetrievedSource

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("ai_debate_lab")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.llm = LLMClient(get_settings())
    app.state.retriever = BM25Retriever()
    log.info("BM25: загружено фрагментов — %s", len(app.state.retriever.chunks))
    yield


app = FastAPI(
    title="AI Debate Lab",
    description="Многоагентное обсуждение идеи: Исследователь, Критик, Оппонент, "
                "Модератор и итоговый отчёт Судьи.",
    version="0.3.0",
    lifespan=lifespan,
)
app.mount("/images", StaticFiles(directory="images"), name="images")


def get_llm(request: Request) -> LLMClient:
    return request.app.state.llm

def get_retriever(request: Request) -> BM25Retriever:
    return request.app.state.retriever

def _retrieve_context(retriever: BM25Retriever, task: str):
    chunks = retriever.search(task, top_k=3)

    sources = [
        RetrievedSource(
            text=chunk.text,
            source=chunk.source,
            score=chunk.score,
        )
        for chunk in chunks
    ]

    context = "\n\n".join(
        f"[Источник: {chunk.source}]\n{chunk.text}"
        for chunk in chunks
    )

    return context, sources

def _build_response(
    req: DebateRequest,
    llm: LLMClient,
    discussion,
    final,
    usage,
    calls,
    started: float,
    retrieved_sources: list[RetrievedSource] | None = None,
    tool_calls: list[dict] | None = None,
) -> DebateResponse:
    sgr = final if isinstance(final, JudgeSGR) else None
    return DebateResponse(
        task=req.task,
        model=llm.model,
        temperature=req.temperature,
        rounds=req.rounds,
        discussion=discussion,
        final_report=sgr.to_report() if sgr else final,
        report_by=JUDGE["title"],
        llm_calls=calls,
        usage=usage,
        latency_seconds=round(time.perf_counter() - started, 3),
        prompt_version=req.prompt_version,
        judge_mode=req.judge_mode,
        judge_analysis=sgr.analysis if sgr else None,
        judge_confidence=sgr.confidence if sgr else None,
        retrieved_sources=retrieved_sources or [],
        tool_calls=tool_calls or [],
    )


def _error_text(e: Exception) -> str:
    if isinstance(e, LLMValidationError):
        return f"Модель вернула JSON, не соответствующий схеме ({e})"
    return f"Ошибка LLM-провайдера ({e})"


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse("index.html")


@app.get("/style.css", include_in_schema=False)
async def get_styles():
    return FileResponse("style.css", media_type="text/css")


@app.get("/roles")
async def roles():
    items = [{"id": rid, "title": ROLES[rid]["title"], "description": ROLES[rid]["description"]}
             for rid in DISCUSSION_ORDER]
    items.append({"id": "judge", "title": JUDGE["title"], "description": JUDGE["description"]})
    return items


@app.get("/health")
async def health(llm: LLMClient = Depends(get_llm)):
    return {"status": "ok", "model": llm.model}


@app.post("/debate", response_model=DebateResponse)
async def debate(
    req: DebateRequest,
    llm: LLMClient = Depends(get_llm),
    retriever: BM25Retriever = Depends(get_retriever),
):
    """Обычный запрос с поиском контекста в базе знаний."""
    started = time.perf_counter()
    if req.use_tools:
        context, sources = "", []
    else:
        context, sources = _retrieve_context(retriever, req.task)

    try:
        discussion, final, usage, calls, tool_calls = await run_debate(
            llm,
            req.task,
            req.temperature,
            req.rounds,
            req.prompt_version,
            req.judge_mode,
            req.security_enabled,
            retrieved_context=context,
            use_tools=req.use_tools,
            retriever=retriever if req.use_tools else None,
        )
    except (LLMError, LLMValidationError) as e:
        raise HTTPException(status_code=502, detail=_error_text(e))

    return _build_response(
        req, llm, discussion, final, usage, calls, started, sources, tool_calls
    )


def _line(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False) + "\n"


@app.post("/debate/stream")
async def debate_stream(
    req: DebateRequest,
    llm: LLMClient = Depends(get_llm),
    retriever: BM25Retriever = Depends(get_retriever),
):
    """Потоковое обсуждение с поиском контекста в базе знаний."""
    started = time.perf_counter()
    if req.use_tools:
        context, sources = "", []
    else:
        context, sources = _retrieve_context(retriever, req.task)

    async def gen():
        try:
            async for ev in debate_events(
                llm,
                req.task,
                req.temperature,
                req.rounds,
                req.prompt_version,
                req.judge_mode,
                req.security_enabled,
                retrieved_context=context,
                use_tools=req.use_tools,
                retriever=retriever if req.use_tools else None,
            ):
                if ev["type"] == "start":
                    yield _line(ev)

                elif ev["type"] == "entry":
                    yield _line({
                        "type": "entry",
                        "entry": ev["entry"].model_dump(),
                    })

                else:
                    resp = _build_response(
                        req,
                        llm,
                        ev["discussion"],
                        ev["final"],
                        ev["usage"],
                        ev["calls"],
                        started,
                        sources,
                    )
                    yield _line({
                        "type": "result",
                        "data": resp.model_dump(),
                    })

        except (LLMError, LLMValidationError) as e:
            yield _line({"type": "error", "detail": _error_text(e)})

        except Exception:
            log.exception("Непредвиденная ошибка в обсуждении")
            yield _line({
                "type": "error",
                "detail": "Внутренняя ошибка сервера",
            })

    return StreamingResponse(
        gen(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )