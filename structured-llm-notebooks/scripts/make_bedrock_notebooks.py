"""Write a *_bedrock.ipynb copy of every notebook. Run from the project root."""

import json
import re
from pathlib import Path

ROOT = Path("notebooks")

SETUP = """> **Amazon Bedrock version.** Set `BEDROCK_MODEL_ARN`, `AWS_PROFILE` and `AWS_REGION` in `.env`,
> then sign in (for SSO: `aws sso login --profile <name>`). The shared setup is in `src/bedrock.py`."""

NOTES = {
    "01_core_extraction": "",
    "03_cfg_codegen": "This notebook runs a small local model because hosted APIs cannot constrain tokens with a grammar, so it makes no Bedrock calls.",
    "01_token_constraints": "JSON-schema cells call Bedrock. Regex and Choice cells still use a small local model, because hosted APIs cannot mask tokens.",
    "06_finetuning": "The GPT-4o-mini accuracy and cost figures below are the original illustrative numbers, not measurements or prices for your Bedrock model. Finetuning itself runs on your own GPU or RunPod.",
    "10_adapters_evaluation": "Where the text mentions `gpt-4o` or `gpt-4o-mini`, this version uses your Bedrock model for both roles.",
    "11_primitives_tools": "The audio example stays commented out: it needs an audio-capable model.",
}

# Applied to the code cells of every notebook
COMMON = [
    ("from src.cost_tracker import print_cost_warning", "from src.bedrock import print_cost_warning"),
    ("from src.config import", "from src.bedrock import"),
    ('model="gpt-4o-mini" if not USE_OLLAMA else "ollama/llama3.1"', "model=get_model()"),
    ('model="gpt-4o-mini",', "model=get_model(),"),
    ('dspy.LM("openai/gpt-4o-mini")', "get_dspy_lm()"),
    ('dspy.LM("openai/gpt-4o", temperature=1.0)', "get_dspy_lm()"),
    ('dspy.Embedder("openai/text-embedding-3-small", batch_size=100)', "get_embedder(batch_size=100)"),
    ('dspy.Embedder("openai/text-embedding-3-small")', "get_embedder()"),
]

# Per-notebook (old, new) replacements, applied to any cell
SPECIFIC = {
    "01_core_extraction": [
        ("import USE_OLLAMA, get_instructor_client, get_openai_client, print_config",
         "import get_instructor_client, get_model, get_openai_client, print_config"),
        ("# Uses the provider set by LLM_PROVIDER in .env (default: openai)", "# Backed by your Bedrock inference profile"),
        ("\n\n# Override per-call if you like — gemini and groq have free API tiers\n"
         '# client = get_instructor_client("gemini")\n# client = get_instructor_client("groq")\n'
         '# client = get_instructor_client("anthropic")', ""),
    ],
    "02_validators": [
        ("import USE_OLLAMA, get_instructor_client", "import get_instructor_client, get_model"),
        ("  # provider from LLM_PROVIDER in .env (default: openai)", "  # Amazon Bedrock"),
    ],
    "03_streaming": [
        ("  # provider from LLM_PROVIDER in .env (default: openai)", "  # Amazon Bedrock"),
        ("- Streaming from Anthropic vs OpenAI (API differences)", "- Streaming Claude on Amazon Bedrock"),
        ("## 6. Streaming API Differences: OpenAI vs Anthropic", "## 6. Streaming on Amazon Bedrock"),
    ],
    "01_signatures_modules": [("- LM configuration (OpenAI + Ollama)", "- LM configuration (Amazon Bedrock)")],
    "01_token_constraints": [
        ("hosted provider backend (structured outputs: OpenAI, Gemini, or Groq)", "Amazon Bedrock structured outputs"),
        ("# endpoint (LLM_PROVIDER in .env).", "# endpoint, here Amazon Bedrock."),
        ("# Note: hard guarantees require the endpoint to honor structured outputs\n"
         "# (OpenAI and Groq's gpt-oss do; Llama on Groq degrades to prompt-only constraints).",
         "# Note: hard guarantees require a model that supports Bedrock structured outputs."),
    ],
    "02_pydantic_pipeline": [("  # provider from LLM_PROVIDER in .env (default: openai)", "  # Amazon Bedrock")],
    "04_vision_structure": [
        ("Ensure you have access to GPT-4o or GPT-4V.", "Your Bedrock model must accept images (Claude models do)."),
        ("Raw GPT-4V", "Raw Prompting"),
        ("raw GPT-4V prompting", "raw prompting"),
        ("`src.config`", "`src.bedrock`"),
        ("# Vision requires a vision-capable model: gpt-4o (openai) and gemini-3.7-flash (gemini) work.\n"
         "# Groq's gpt-oss-120b has no vision — switch LLM_PROVIDER or keep openai for this notebook.",
         "# Vision requires a vision-capable model on Bedrock (Claude models are)."),
        ("cost toggles in `.env` keep working", "settings in `.env` apply to both"),
    ],
    "07_module_catalog": [("(OpenAI gpt-4o here; .env switches providers)", "(Amazon Bedrock)")],
    "08_embeddings": [
        ("Hosted models via litellm (OpenAI `text-embedding-3-small`)", "Hosted models via litellm (Amazon Titan Text Embeddings V2)"),
        ('`"openai/text-embedding-3-small"`', '`"bedrock/amazon.titan-embed-text-v2:0"`'),
        ("using the provider key from your `.env`", "using your AWS profile"),
        ("`openai/text-embedding-3-small`", "`amazon.titan-embed-text-v2:0`"),
        ("1536-dimensional", "1024-dimensional"),
        ("change `EMBEDDING_MODEL` in `.env`", "change `BEDROCK_EMBEDDING_MODEL` in `.env`"),
        ("`gemini/text-embedding-004`", "`cohere.embed-english-v3`"),
        ("defaults to openai/text-embedding-3-small,", "defaults to amazon.titan-embed-text-v2:0,"),
        ("override with EMBEDDING_MODEL in .env (litellm routes any supported model)",
         "override with BEDROCK_EMBEDDING_MODEL in .env"),
        ("assert embeddings.shape == (2, 1536)", "assert embeddings.shape == (2, 1024)"),
        ("2 texts x 1536-dim", "2 texts x 1024-dim"),
        ("import get_embedder, print_config", "import get_embedder, print_config"),
    ],
    "09_optimizer_catalog": [("import get_dspy_lm, print_config", "import get_dspy_lm, get_embedder, print_config")],
    "10_adapters_evaluation": [
        ("(gpt-4o here)", "(Bedrock)"),
        ("the extractor is a cheap mini model", "the extractor reuses the same model"),
        ("gpt-4o-mini extracted the answer field", "the extractor pulled out the answer field"),
    ],
    "11_primitives_tools": [
        ("import get_dspy_lm, print_config", "import get_dspy_lm, get_embedder, print_config"),
        ("`src.config`", "`src.bedrock`"),
    ],
}

# Whole cells that need rewriting: {notebook: {cell index: new source}}
REWRITE = {
    "02_pydantic_pipeline": {9: 'from pydantic import ValidationError\n\n\nclass ValidatedProduct(BaseModel):\n    name: str\n    price: float = Field(gt=0, description="Price must be positive")\n    quantity: int = Field(ge=0, le=1000, description="Quantity between 0 and 1000")\n    sku: str = Field(pattern=r"^[A-Z]{3}-\\d{4}$", description="Format: ABC-1234")\n\n\nproduct_text = "Product: Wireless Mouse, Price: $-2, Qty: -10, SKU: WMS-2048"\n\nresult = model(f"Extract: {product_text}", ValidatedProduct)\nprint(f"Model output: {result}")\n\n# Bedrock enforces the JSON shape, but not ranges such as gt=0, so Pydantic checks them here.\ntry:\n    product = ValidatedProduct.model_validate_json(result)\n    print(f"Product: {product.name}")\n    print(f"Price: ${product.price}")\n    print(f"Quantity: {product.quantity}")\n    print(f"SKU: {product.sku}")\nexcept ValidationError as e:\n    print("Validation failed (expected for this bad input):")\n    for error in e.errors():\n        print(f"  {error[\'loc\'][0]}: {error[\'msg\']}")'},
    "03_streaming": {13: '''class Person(BaseModel):
    name: str
    age: int
    city: str


def stream_extract(client, text: str):
    """Same Instructor code as with any provider; only the client differs."""
    yield from client.chat.completions.create_partial(
        model=get_model(),
        response_model=Person,
        messages=[{"role": "user", "content": text}],
        max_tokens=1024,
    )


for partial in stream_extract(client, "Alice, 30, lives in New York"):
    print(partial.model_dump_json())'''},
    "04_local_pipeline": {
        0: """# Instructor + Amazon Bedrock — Structured Extraction Pipeline

**Week 1 | Notebook 4 of 4**

**What you'll learn:**
- Instructor on Amazon Bedrock, with the same API as any other provider
- Measuring extraction accuracy and latency
- Estimating cost at scale
- A PII extraction and redaction pipeline

The original notebook runs everything locally with Ollama. **This version sends the text to Amazon Bedrock in your AWS account.**""",
        2: "## 1. Setup — Amazon Bedrock",
        3: "from src.bedrock import print_config\n\nprint_config()",
        4: """from typing import Literal

from pydantic import BaseModel, Field

from src.bedrock import get_instructor_client, get_model

client = get_instructor_client()
print("✅ Instructor connected to Amazon Bedrock")""",
        5: "## 2. Instructor on Bedrock — Same API Everywhere",
        7: "## 3. Benchmark: Accuracy and Latency",
        9: "## 4. Cost Analysis at Scale",
        10: """# Fill in your model's prices from https://aws.amazon.com/bedrock/pricing/
PRICE_PER_1K_INPUT = 0.003  # example value, USD
PRICE_PER_1K_OUTPUT = 0.015  # example value, USD

monthly_calls = 10_000
input_tokens, output_tokens = 500, 100  # assumed per extraction

per_call = (input_tokens * PRICE_PER_1K_INPUT + output_tokens * PRICE_PER_1K_OUTPUT) / 1000
print(f"Estimated monthly cost for {monthly_calls:,} extractions: ${per_call * monthly_calls:.2f}")""",
        11: "## 5. Scaling Up on Bedrock",
        12: """print("Options for production scale:")
print("   1. Batch inference for large offline jobs")
print("   2. Cross-region inference profiles for higher throughput")
print("   3. Prompt caching for long, repeated instructions")
print("   Check that your model and region support the option you pick.")""",
        13: "## 6. PII Extraction Pipeline",
    },
}
REPLACE_IN_04 = [
    ('model="qwen3:8b",  # Local model', "model=get_model(),"),
    ("# EXACTLY the same code as with OpenAI — only the model name changes", "# EXACTLY the same Instructor code — only the client differs"),
    ('model="qwen3:8b",', "model=get_model(),"),
    ('model="qwen3.5:0.8b",', "model=get_model(),"),
    ("Local accuracy:", "Accuracy:"),
    ("Local total time:", "Total time:"),
    ("local_correct", "correct"),
    ("local_time", "total_time"),
    ('"""Extract PII while keeping all processing local."""', '"""Extract and redact PII."""'),
    ("# All processing happens locally — no data leaves your machine",
     "# The text is sent to Amazon Bedrock in your AWS account (it does not stay on this machine)"),
    ("Extracted PII (local processing only):", "Extracted PII:"),
]
SPECIFIC["04_local_pipeline"] = REPLACE_IN_04

unused = []
for path in sorted(ROOT.rglob("*.ipynb")):
    if path.stem.endswith("_bedrock"):
        continue
    nb = json.loads(path.read_text(encoding="utf-8"))
    name = path.stem
    pairs = SPECIFIC.get(name, [])
    hit = set()
    for i, cell in enumerate(nb["cells"]):
        src = "".join(cell["source"])
        if i in REWRITE.get(name, {}):
            src = REWRITE[name][i]
        else:
            # specific first, so they can match the original text
            for old, new in pairs:
                if old in src:
                    src, _ = src.replace(old, new), hit.add(old)
            if cell["cell_type"] == "code":
                for old, new in COMMON:
                    src = src.replace(old, new)
        cell["source"] = src.splitlines(keepends=True)
        if cell["cell_type"] == "code":
            cell["outputs"], cell["execution_count"] = [], None
    unused += [(name, old) for old, _ in pairs if old not in hit]

    note = NOTES.get(name)
    text = SETUP + (f"\n>\n> {note}" if note else "")
    banner = {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}
    if nb.get("nbformat_minor", 0) >= 5:
        banner["id"] = "bedrock-setup"
    nb["cells"].insert(1, banner)

    out = path.with_name(f"{name}_bedrock.ipynb")
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print("wrote", out)

print("UNMATCHED:", unused)
leftover = re.compile(r"gpt-|openai/|ollama|OLLAMA|qwen3|src\.config|cost_tracker|get_openai_model|LLM_PROVIDER", re.I)
for path in sorted(ROOT.rglob("*_bedrock.ipynb")):
    for i, cell in enumerate(json.loads(path.read_text(encoding="utf-8"))["cells"]):
        for line in "".join(cell["source"]).splitlines():
            if leftover.search(line):
                print(f"LEFT {path.stem}[{i}] {line.strip()[:110]}")
