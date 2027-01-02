# Outlines: the model can only write valid output

## The idea
Instead of checking the answer afterwards, Outlines **restricts what the model is allowed to write**. Text that breaks the format is never produced.

Think of it as a form with fixed boxes: you cannot write outside them.

## Smallest example
```python
from pydantic import BaseModel
from src.bedrock import get_outlines_model

class User(BaseModel):
    name: str
    age: int

model = get_outlines_model()
result = model("Extract: Jane, 28", User)   # returns a JSON string
user = User.model_validate_json(result)     # turn it into an object
```

## How it works
A model writes one token (a word piece) at a time. At each step, Outlines blocks every token that would break your format.

```
allowed so far: {"age":        next token "28"     ✅
                               next token "twenty" ❌ blocked
```

## Two ways to run it
This is the most important thing to understand.

| | Local model | Hosted API (such as Bedrock) |
|---|---|---|
| Who enforces the format | Outlines, token by token | The provider's structured-output feature |
| JSON schema | ✅ | ✅ if the model supports it |
| Regex, choice, grammar | ✅ | ❌ |

So in the Bedrock notebooks, JSON cells call Bedrock, while regex, choice and grammar cells run a small local model.

## Output types
| Type | Use it for | Example |
|---|---|---|
| Pydantic / JSON schema | Records | an invoice with line items |
| `Regex` | Fixed patterns | phone numbers, dates, IDs |
| `Choice` | One of a list | positive, negative, neutral |
| `CFG` (grammar) | Code-like languages | SQL queries, a custom DSL |

## Watch out
- A **valid format is not a correct answer**. The JSON can be well formed and still hold the wrong number.
- Custom Pydantic validators do not steer generation. They run only when you validate the result.
- There is no automatic retry.
- On Bedrock, limits such as minimum or maximum length are passed to the model as a hint, not enforced during generation.

## Notebooks
| Notebook | What you learn |
|---|---|
| [01 Token constraints](../notebooks/02_outlines/01_token_constraints_bedrock.ipynb) | JSON, regex and choice output |
| [02 Pydantic pipeline](../notebooks/02_outlines/02_pydantic_pipeline_bedrock.ipynb) | Nested models, batches, edge cases |
| [03 Grammars](../notebooks/02_outlines/03_cfg_codegen_bedrock.ipynb) | Valid SQL and code (local model only) |
| [04 Vision](../notebooks/02_outlines/04_vision_structure_bedrock.ipynb) | Images of invoices and charts to data |

Next: [Instructor](instructor.md) · [DSPy](dspy.md) · [Comparison](comparison.md)
