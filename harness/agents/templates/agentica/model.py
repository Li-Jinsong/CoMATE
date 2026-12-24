"""
Model configuration: identifiers, context limits, and inference settings.
"""

from dataclasses import dataclass

from agentica.common import ReasoningEffort


@dataclass(slots=True, frozen=True)
class ModelConfig:
    main_agent_model: str
    subagent_model: str
    max_context: int
    reasoning_effort: ReasoningEffort


def _single_model_config(
    model_name: str,
    *,
    max_context: int,
    reasoning_effort: ReasoningEffort,
) -> ModelConfig:
    return ModelConfig(
        main_agent_model=model_name,
        subagent_model=model_name,
        max_context=max_context,
        reasoning_effort=reasoning_effort,
    )


# Opus 4.6
OPUS_4_6 = _single_model_config(
    "anthropic/claude-opus-4-6",
    max_context=200_000,
    reasoning_effort="high",
)

# GPT 5.2
GPT_5_2 = _single_model_config(
    "openai/gpt-5.2",
    max_context=400_000,
    reasoning_effort="high",
)

# GPT 5.4
GPT_5_4 = _single_model_config(
    "openai/gpt-5.4",
    max_context=400_000,
    reasoning_effort="high",
)

# GPT 5.5
GPT_5_5 = _single_model_config(
    "openai/gpt-5.5",
    max_context=400_000,
    reasoning_effort="high",
)

_MODEL_ALIASES: dict[str, ModelConfig] = {
    "opus_4_6": OPUS_4_6,
    "anthropic/claude-opus-4-6": OPUS_4_6,
    "gpt_5_2": GPT_5_2,
    "gpt-5.2": GPT_5_2,
    "openai/gpt-5.2": GPT_5_2,
    "gpt_5_4": GPT_5_4,
    "gpt-5.4": GPT_5_4,
    "openai/gpt-5.4": GPT_5_4,
    "gpt_5_5": GPT_5_5,
    "gpt-5.5": GPT_5_5,
    "openai/gpt-5.5": GPT_5_5,
}


def resolve_model_config(name: str | None) -> ModelConfig | None:
    normalized = (name or "").strip().lower()
    if not normalized:
        return None
    if normalized in _MODEL_ALIASES:
        return _MODEL_ALIASES[normalized]
    if normalized.startswith("openai/") or normalized.startswith("anthropic/"):
        provider, model_name = normalized.split("/", 1)
        max_context = 400_000 if provider == "openai" else 200_000
        return _single_model_config(
            f"{provider}/{model_name}",
            max_context=max_context,
            reasoning_effort="high",
        )
    # A bare name is treated as an OpenAI model or deployment. The Agentica server
    # expects provider/model syntax, so it gains the provider prefix here; the
    # direct OpenAI transport strips the prefix again before the HTTP request.
    return _single_model_config(
        f"openai/{normalized}",
        max_context=400_000,
        reasoning_effort="high",
    )
