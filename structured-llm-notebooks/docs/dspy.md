# DSPy: program the model instead of writing prompts

## The idea
You say **what goes in and what comes out**. DSPy writes the prompt. With examples and a score, it can also **improve the prompt for you**.

Think of it as training a new colleague: give the job description, some examples and a way to mark the work.

## Smallest example
```python
import dspy
from src.bedrock import get_dspy_lm

dspy.configure(lm=get_dspy_lm())

qa = dspy.ChainOfThought("question -> answer")
print(qa(question="What is 17 * 23?").answer)
```

## Three building blocks
**1. Signature**: the task.
```python
class Sentiment(dspy.Signature):
    """Classify the sentiment of a review."""
    review: str = dspy.InputField()
    label: str = dspy.OutputField(desc="positive, negative or neutral")
```

**2. Module**: how to solve it.

| Module | What it does |
|---|---|
| `Predict` | Answers directly |
| `ChainOfThought` | Reasons first, then answers |
| `ProgramOfThought` | Writes and runs code for maths |
| `ReAct` | An agent that uses your tools |

**3. Optimizer**: makes it better.
```python
def metric(example, prediction, trace=None):
    return example.label == prediction.label

trainset = [
    dspy.Example(review="Loved it", label="positive").with_inputs("review"),
    dspy.Example(review="Broke in a day", label="negative").with_inputs("review"),
]

optimizer = dspy.BootstrapFewShot(metric=metric)
better = optimizer.compile(dspy.Predict(Sentiment), trainset=trainset)
```
Two examples only show the shape. Use many more for real work.

| Optimizer | What it improves | Cost |
|---|---|---|
| `BootstrapFewShot` | Adds good examples to the prompt | Low |
| `MIPROv2` | Instructions and examples | Medium |
| `GEPA` | Rewrites instructions from feedback on failures | High |

## Watch out
- Optimizers make **many model calls**. Start small.
- You need a good metric. DSPy will faithfully optimize a wrong one.
- There is more to learn than with the other two libraries.

## Notebooks
Start with 01 and 02, then pick what you need.

| Notebook | What you learn |
|---|---|
| [01 Signatures and modules](../notebooks/06_dspy/01_signatures_modules_bedrock.ipynb) | The basics |
| [02 Optimizers](../notebooks/06_dspy/02_optimizers_bedrock.ipynb) | `BootstrapFewShot` and `MIPROv2` |
| [03 RAG pipeline](../notebooks/06_dspy/03_rag_pipeline_bedrock.ipynb) | Answering from documents |
| [04 ReAct agent](../notebooks/06_dspy/04_react_agent_bedrock.ipynb) | Agents with tools |
| [05 GEPA](../notebooks/06_dspy/05_gepa_optimizer_bedrock.ipynb) | Evolving prompts |
| [06 Finetuning](../notebooks/06_dspy/06_finetuning_bedrock.ipynb) | Training a small model (needs a GPU) |
| [07 Module catalog](../notebooks/06_dspy/07_module_catalog_bedrock.ipynb) | All the modules |
| [08 Embeddings](../notebooks/06_dspy/08_embeddings_bedrock.ipynb) | Text as vectors |
| [09 Optimizer catalog](../notebooks/06_dspy/09_optimizer_catalog_bedrock.ipynb) | All the optimizers |
| [10 Adapters and evaluation](../notebooks/06_dspy/10_adapters_evaluation_bedrock.ipynb) | Prompt formats and scoring |
| [11 Primitives and tools](../notebooks/06_dspy/11_primitives_tools_bedrock.ipynb) | Data types and retrievers |
| [12 GEPA deep dive](../notebooks/06_dspy/12_gepa_deep_dive_bedrock.ipynb) | GEPA step by step |

Next: [Instructor](instructor.md) · [Outlines](outlines.md) · [Comparison](comparison.md)
