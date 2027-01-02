"""
Amazon Bedrock version of src/config.py, used by the *_bedrock.ipynb notebooks.

Settings (in .env):
    BEDROCK_MODEL_ARN        required: your inference profile ARN
    AWS_PROFILE              optional: AWS profile (for SSO: aws sso login --profile <name>)
    AWS_REGION               optional: defaults to us-west-2
    BEDROCK_BASE_MODEL       optional: model id behind the ARN, e.g. anthropic.claude-sonnet-4-6
    BEDROCK_EMBEDDING_MODEL  optional: defaults to amazon.titan-embed-text-v2:0

Instructor, Outlines and the raw-prompting cells all expect an OpenAI client, so
get_openai_client() returns one that sends every request to Bedrock via LiteLLM.
DSPy talks to Bedrock through LiteLLM directly.
"""

import os
from functools import lru_cache

import boto3
import litellm
from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from src.config import DSPY_OPTIMIZER_TRIALS, SAMPLE_SIZE, _RetryingInstructor  # loads .env
from src.cost_tracker import NOTEBOOK_ESTIMATES

__all__ = [
    "DSPY_OPTIMIZER_TRIALS",
    "SAMPLE_SIZE",
    "get_async_openai_client",
    "get_dspy_lm",
    "get_embedder",
    "get_instructor_client",
    "get_model",
    "get_openai_client",
    "get_outlines_model",
    "print_config",
    "print_cost_warning",
]

AWS_PROFILE = os.getenv("AWS_PROFILE") or None
if not AWS_PROFILE:
    os.environ.pop("AWS_PROFILE", None)  # a blank line in .env would otherwise break boto3
AWS_REGION = os.getenv("AWS_REGION") or "us-west-2"
EMBEDDING_MODEL = os.getenv("BEDROCK_EMBEDDING_MODEL") or "amazon.titan-embed-text-v2:0"
MAX_TOKENS = 4096


def _model_arn() -> str:
    arn = os.getenv("BEDROCK_MODEL_ARN")
    if not arn:
        raise ValueError("Set BEDROCK_MODEL_ARN in your .env file.")
    return arn


@lru_cache
def _base_model() -> str | None:
    """Model id behind the inference profile.

    An ARN does not say which model it points to, and LiteLLM needs to know in
    order to use Bedrock's structured output.
    """
    if os.getenv("BEDROCK_BASE_MODEL"):
        return os.environ["BEDROCK_BASE_MODEL"]
    try:
        session = boto3.Session(profile_name=AWS_PROFILE, region_name=AWS_REGION)
        profile = session.client("bedrock").get_inference_profile(
            inferenceProfileIdentifier=_model_arn()
        )
        return profile["models"][0]["modelArn"].split("/")[-1]
    except Exception as e:
        print(
            f"ℹ️ Could not look up the model behind your ARN ({type(e).__name__}). "
            "Continuing without it. If you know the model id, set BEDROCK_BASE_MODEL in .env."
        )
        return None


def _litellm_target() -> dict:
    """LiteLLM arguments that select the model and AWS account."""
    base = _base_model()
    target = {"aws_region_name": AWS_REGION}
    if base:
        target.update(model=f"bedrock/converse/{base}", model_id=_model_arn())
    else:
        target.update(model=f"bedrock/converse/{_model_arn()}")
    if AWS_PROFILE:
        target["aws_profile_name"] = AWS_PROFILE
    return target


def get_model(provider: str | None = None) -> str:
    """Name shown in printouts and passed as `model=`. The ARN decides what actually runs."""
    return _base_model() or "bedrock-inference-profile"


# ---------------------------------------------------------------------------
# OpenAI-compatible client backed by Bedrock
# ---------------------------------------------------------------------------
_UNSUPPORTED_SCHEMA_KEYS = (
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "maxItems",
)


def _bedrock_schema(node):
    """Adapt a JSON schema to Bedrock's structured-output rules.

    Objects must forbid extra properties, and range/length limits are not
    accepted, so they move into the description. Pydantic still checks them.
    """
    if isinstance(node, list):
        return [_bedrock_schema(item) for item in node]
    if not isinstance(node, dict):
        return node

    out, limits = {}, []
    for key, value in node.items():
        if key in _UNSUPPORTED_SCHEMA_KEYS and not isinstance(value, dict):
            limits.append(f"{key}: {value}")
        elif key in ("properties", "$defs", "definitions"):
            # the keys here are field names, not schema keywords
            out[key] = {name: _bedrock_schema(sub) for name, sub in value.items()}
        else:
            out[key] = _bedrock_schema(value)
    if out.get("type") == "object" and "properties" in out:
        out["additionalProperties"] = False
    if limits:
        out["description"] = f"{out.get('description', '')} ({', '.join(limits)})".strip()
    return out


def _request(kwargs: dict) -> dict:
    """Turn OpenAI chat.completions arguments into LiteLLM arguments."""
    # Newer Claude models on Bedrock reject sampling settings, so they are not sent.
    for key in ("model", "temperature", "top_p"):
        kwargs.pop(key, None)
    response_format = kwargs.get("response_format")
    if isinstance(response_format, dict) and "json_schema" in response_format:
        spec = response_format["json_schema"]
        kwargs["response_format"] = {
            **response_format,
            "json_schema": {**spec, "schema": _bedrock_schema(spec["schema"])},
        }
    kwargs.setdefault("max_tokens", MAX_TOKENS)
    return {**kwargs, **_litellm_target(), "drop_params": True}


def _force_json(request: dict) -> bool:
    """Without the model name, LiteLLM only offers the JSON schema and the model may
    answer in plain text. Send the schema as a tool the model must call instead.
    """
    response_format = request.get("response_format")
    if (
        _base_model()
        or request.get("stream")
        or request.get("tools")
        or not isinstance(response_format, dict)
        or "json_schema" not in response_format
    ):
        return False
    schema = request.pop("response_format")["json_schema"]["schema"]
    request["tools"] = [{"type": "function", "function": {"name": "answer", "parameters": schema}}]
    request["tool_choice"] = {"type": "function", "function": {"name": "answer"}}
    return True


def _completion(response, forced: bool) -> ChatCompletion:
    completion = ChatCompletion.model_validate(response.model_dump())
    if forced:
        choice = completion.choices[0]
        if choice.message.tool_calls:
            choice.message.content = choice.message.tool_calls[0].function.arguments
            choice.message.tool_calls = None
            choice.finish_reason = "stop"
    return completion


def _create(**kwargs):
    request = _request(kwargs)
    forced = _force_json(request)
    response = litellm.completion(**request)
    if kwargs.get("stream"):
        return (ChatCompletionChunk.model_validate(c.model_dump()) for c in response)
    return _completion(response, forced)


async def _acreate(**kwargs):
    request = _request(kwargs)
    forced = _force_json(request)
    response = await litellm.acompletion(**request)
    if kwargs.get("stream"):
        return (ChatCompletionChunk.model_validate(c.model_dump()) async for c in response)
    return _completion(response, forced)


class _Chat:
    def __init__(self, create):
        self.completions = type("Completions", (), {"create": staticmethod(create)})()


class BedrockOpenAI(OpenAI):
    """An `OpenAI` client (so libraries accept it) whose chat calls go to Bedrock."""

    def __init__(self):
        super().__init__(api_key="unused-bedrock-uses-aws-credentials")

    @property
    def chat(self):
        return _Chat(_create)


class AsyncBedrockOpenAI(AsyncOpenAI):
    def __init__(self):
        super().__init__(api_key="unused-bedrock-uses-aws-credentials")

    @property
    def chat(self):
        return _Chat(_acreate)


def get_openai_client(provider: str | None = None) -> OpenAI:
    return BedrockOpenAI()


def get_async_openai_client(provider: str | None = None) -> AsyncOpenAI:
    return AsyncBedrockOpenAI()


# ---------------------------------------------------------------------------
# Library helpers
# ---------------------------------------------------------------------------
def get_instructor_client(provider: str | None = None):
    import instructor

    return _RetryingInstructor(instructor.from_openai(get_openai_client()))


def get_outlines_model(provider: str | None = None):
    import outlines

    return outlines.from_openai(get_openai_client(), get_model())


def get_dspy_lm(provider: str | None = None):
    import dspy

    target = _litellm_target()
    return dspy.LM(
        target.pop("model"),
        max_tokens=MAX_TOKENS,
        # DSPy's optimizers set temperature on their own; drop it before it reaches Bedrock.
        additional_drop_params=["temperature", "top_p"],
        **target,
    )


def get_embedder(model: str | None = None, **kwargs):
    import dspy

    if AWS_PROFILE:
        kwargs["aws_profile_name"] = AWS_PROFILE
    return dspy.Embedder(
        f"bedrock/{model or EMBEDDING_MODEL}", aws_region_name=AWS_REGION, **kwargs
    )


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def print_config() -> None:
    print("=" * 50)
    print("LLM Libraries — Amazon Bedrock configuration")
    print("=" * 50)
    print(f"AWS_PROFILE:       {AWS_PROFILE or '(default credentials)'}")
    print(f"AWS_REGION:        {AWS_REGION}")
    print(f"Model:             {get_model()}")
    print(f"Embedding model:   {EMBEDDING_MODEL}")
    print(f"SAMPLE_SIZE:       {SAMPLE_SIZE}")
    print(f"DSPY_TRIALS:       {DSPY_OPTIMIZER_TRIALS}")
    print("=" * 50)


def print_cost_warning(notebook_path: str) -> None:
    info = NOTEBOOK_ESTIMATES.get(notebook_path, {})
    print("💰 COST NOTE")
    print("-" * 40)
    print(f"Notebook:  {notebook_path}")
    print(f"Task:      {info.get('description', 'N/A')}")
    print(f"Calls:     ~{info.get('calls', 'N/A')}")
    print("Billed to your AWS account at your Bedrock model's token prices.")
    print("-" * 40)
