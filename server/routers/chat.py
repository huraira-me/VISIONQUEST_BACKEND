from __future__ import annotations

from fastapi import APIRouter

from backend.server.schemas import (
    ChatRequest,
    ChatResponse,
    GreetingResponse,
    LlmUsageLimitUpdate,
    LlmUsageResponse,
    StopRequest,
    StopResponse,
)

router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.get("/greeting", response_model=GreetingResponse)
def greeting() -> GreetingResponse:
    from backend.Engine.assistant import greeting_reply

    return GreetingResponse(**greeting_reply())


@router.post("/new", response_model=GreetingResponse)
def new_chat() -> GreetingResponse:
    from backend.Engine.assistant import new_conversation

    return GreetingResponse(**new_conversation())


@router.post("/stop", response_model=StopResponse)
def stop(payload: StopRequest | None = None) -> StopResponse:
    from backend.Engine.assistant import stop_assistant

    reason = (payload.reason if payload else "") or "enough"
    return StopResponse(**stop_assistant(reason=reason))


@router.post("", response_model=ChatResponse)
def send_message(payload: ChatRequest) -> ChatResponse:
    from backend.Engine.assistant import handle_text_command

    return ChatResponse(
        **handle_text_command(
            payload.message,
            source="text",
            image_data=payload.imageData,
        )
    )


@router.post("/voice", response_model=ChatResponse)
def send_voice_command(payload: ChatRequest | None = None) -> ChatResponse:
    from backend.Engine.assistant import handle_voice_command

    return ChatResponse(
        **handle_voice_command(payload.imageData if payload else "")
    )


def _usage_response() -> LlmUsageResponse:
    from backend.Engine import db, llm, llm_usage

    model = llm.model_name()
    history = db.get_llm_usage_history(model, days=7)
    return LlmUsageResponse(
        **db.get_llm_usage(model),
        apiConfigured=llm.is_configured(),
        usageHistory=history,
        chartSvg=llm_usage.usage_chart_svg(history),
    )


@router.get("/usage", response_model=LlmUsageResponse)
def get_usage() -> LlmUsageResponse:
    return _usage_response()


@router.put("/usage/limit", response_model=LlmUsageResponse)
def update_usage_limit(payload: LlmUsageLimitUpdate) -> LlmUsageResponse:
    from backend.Engine import db, llm

    db.set_llm_daily_token_limit(llm.model_name(), payload.dailyTokenLimit)
    return _usage_response()

