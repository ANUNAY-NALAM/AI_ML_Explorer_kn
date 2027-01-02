# Instructor vs Outlines vs DSPy

## In one line each
- **[Instructor](instructor.md):** *check* the answer and ask again if it is wrong.
- **[Outlines](outlines.md):** *prevent* a wrong format from being written.
- **[DSPy](dspy.md):** *improve* the prompt automatically.

## Side by side
| | Instructor | Outlines | DSPy |
|---|---|---|---|
| Main goal | Typed, validated data | Guaranteed format | Better quality |
| You write | A Pydantic class and a prompt | A schema, regex or grammar and a prompt | A signature, a metric and examples |
| When output is wrong | Retries with the error | Format cannot be wrong* | Optimize the program beforehand |
| Returns | Python object | JSON or text string | `Prediction` object |
| Custom rules | Validators, enforced by retry | Not during generation | Metrics and your own checks |
| Extra model calls | Only on retry | None | Many while optimizing |
| Agents and RAG | No | No | Yes |
| Learning effort | Low | Low to medium | Medium to high |

\* Fully true for local models. With a hosted API it depends on the provider's structured-output support.

## The same task three ways
Task: get the name and age from "Jane is 28".

```python
class User(BaseModel):
    name: str
    age: int
```

**Instructor**
```python
user = get_instructor_client().chat.completions.create(
    model=get_model(), response_model=User,
    messages=[{"role": "user", "content": "Jane is 28"}],
)
```

**Outlines**
```python
result = get_outlines_model()("Extract: Jane is 28", User)
user = User.model_validate_json(result)
```

**DSPy**
```python
class Extract(dspy.Signature):
    text: str = dspy.InputField()
    user: User = dspy.OutputField()

dspy.configure(lm=get_dspy_lm())
user = dspy.Predict(Extract)(text="Jane is 28").user
```

## Which should I use?
| If you need... | Use |
|---|---|
| Data from text, quickly | Instructor |
| Business rules checked and corrected | Instructor |
| An exact pattern, SQL or grammar from a local model | Outlines |
| Large batches with no retry cost | Outlines |
| Higher accuracy, and you can score answers | DSPy |
| A multi-step pipeline, RAG or an agent | DSPy |

Not sure? **Start with Instructor.**

## Using them together
They solve different problems, so they can share a project. For example, use DSPy for the multi-step reasoning, and Instructor or Outlines for the extraction step that feeds your database.

## Suggested reading order
1. [Instructor 01](../notebooks/01_instructor/01_core_extraction_bedrock.ipynb) and [02](../notebooks/01_instructor/02_validators_bedrock.ipynb)
2. [Outlines 01](../notebooks/02_outlines/01_token_constraints_bedrock.ipynb)
3. [DSPy 01](../notebooks/06_dspy/01_signatures_modules_bedrock.ipynb) and [02](../notebooks/06_dspy/02_optimizers_bedrock.ipynb)

The links open the Bedrock versions. The originals sit beside them, without the `_bedrock` suffix.
