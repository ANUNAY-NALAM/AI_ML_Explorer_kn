# Instructor: typed answers from an LLM

## The idea
You describe the data you want as a Python class. Instructor asks the model for it, checks the reply, and **asks again if the reply is wrong**.

Think of it as a form with rules: the model fills it in, and gets it back if a field is invalid.

## Smallest example
```python
from pydantic import BaseModel
from src.bedrock import get_instructor_client, get_model

class User(BaseModel):
    name: str
    age: int

client = get_instructor_client()
user = client.chat.completions.create(
    model=get_model(),
    response_model=User,   # the shape you want back
    messages=[{"role": "user", "content": "John Smith is 30 years old"}],
)
print(user.name, user.age)  # a real Python object, not text
```

## How it works
```
your class → model replies → Pydantic checks it → valid?  yes → object
                   ↑                                │
                   └────── error message sent back ─┘ no (up to max_retries)
```

## Key features
**Validators** are your own rules. The error text is what the model reads when it retries.

```python
from pydantic import field_validator

class Link(BaseModel):
    url: str

    @field_validator("url")
    @classmethod
    def must_be_https(cls, v):
        if not v.startswith("https://"):
            raise ValueError("URL must start with https://")
        return v
```
Pass `max_retries=3` to `create()` to allow corrections.

**Streaming** shows results while they are being written:
- `create_partial`: one object that fills in field by field
- `create_iterable`: a list, one item at a time

## Good and not so good
| Good at | Weak at |
|---|---|
| Extraction and classification | Improving your prompts for you |
| Easy to learn, little code | Forcing the format while the model writes (it checks afterwards) |
| Custom rules with retries | Retries cost extra calls and can still fail |

## Notebooks
| Notebook | What you learn |
|---|---|
| [01 Core extraction](../notebooks/01_instructor/01_core_extraction_bedrock.ipynb) | `response_model`, field descriptions, nested and optional fields |
| [02 Validators](../notebooks/01_instructor/02_validators_bedrock.ipynb) | Custom rules, retries, cross-field checks |
| [03 Streaming](../notebooks/01_instructor/03_streaming_bedrock.ipynb) | Partial objects, lists, async, a Gradio demo |
| [04 Pipeline](../notebooks/01_instructor/04_local_pipeline_bedrock.ipynb) | Accuracy, cost and PII extraction. The [original](../notebooks/01_instructor/04_local_pipeline.ipynb) runs locally with Ollama |

Next: [Outlines](outlines.md) · [DSPy](dspy.md) · [Comparison](comparison.md)
