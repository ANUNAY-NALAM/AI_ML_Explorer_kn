# What happens in each notebook

A step-by-step walkthrough of all 20 notebooks. For a short introduction to the three libraries, read [comparison.md](comparison.md) first.

**Contents:** [How the Bedrock versions work](#how-the-bedrock-versions-work) · [Instructor](#part-1-instructor) · [Outlines](#part-2-outlines) · [DSPy](#part-3-dspy) · [Before you run](#before-you-run)

## How the Bedrock versions work

Each notebook has a `*_bedrock.ipynb` copy. The lessons are the same; only the connection to the model changes, through [src/bedrock.py](../src/bedrock.py).

```
Instructor, Outlines, plain calls ─► stand-in "OpenAI" client ─► LiteLLM ─► Amazon Bedrock
DSPy ─────────────────────────────────────────────────────────► LiteLLM ─► Amazon Bedrock
```

- `.env` holds your ARN, AWS profile and region.
- Temperature and `top_p` settings are not sent, because newer Claude models can reject them.
- The helper tries to look up which model your ARN points to. If your role is not allowed to, you see an `ℹ️` message and it forces JSON output another way.
- Range and length limits (such as `gt=0`) are passed to the model as hints. Pydantic still checks them afterwards.

The descriptions below follow the original notebooks. Where the Bedrock copy differs, it says so.

---

## Part 1: Instructor

Instructor returns a checked Python object, and asks the model again if a check fails.

### 01. Core extraction
[Bedrock](../notebooks/01_instructor/01_core_extraction_bedrock.ipynb) · [Original](../notebooks/01_instructor/01_core_extraction.ipynb)

1. **Connect.** One line creates a client that accepts `response_model`.
2. **First extraction.** "John Smith is 30 years old..." becomes a `User` with name, age and email.
3. **Field descriptions.** A product review becomes a `ProductReview`. The text in `Field(description=...)` guides the model, and `rating` must be 1 to 5.
4. **Nested models.** A `Customer` contains `Address` objects, with a pattern check on the zip code.
5. **Optional fields.** Three contacts with missing details; missing values become `None`.
6. **Type safety.** A function accepts a `Customer`, so editors and type checkers can catch mistakes.
7. **Comparison.** Asking for JSON in plain words, then parsing by hand, against Instructor.

**Takeaway:** describe the shape once, and get an object instead of text.

### 02. Validators
[Bedrock](../notebooks/01_instructor/02_validators_bedrock.ipynb) · [Original](../notebooks/01_instructor/02_validators.ipynb)

1. **Custom rules.** `EmailAddress` requires an `@`, and the domain must match the address. A deliberately bad value shows the error.
2. **Retries.** With `max_retries=3`, a failed check is sent back to the model to fix.
3. **Logging.** A "URL must start with https://" rule, with logs on so you can see retries.
4. **Error message.** This cell only *prints an example* of what the model would see. It is not a captured retry.
5. **Rules across fields.** An event's end date cannot be before its start date.
6. **Tenacity.** Adds waiting and retrying around the whole call, for network or rate-limit failures.

**Takeaway:** write the error message as an instruction, because the model reads it.

### 03. Streaming
[Bedrock](../notebooks/01_instructor/03_streaming_bedrock.ipynb) · [Original](../notebooks/01_instructor/03_streaming.ipynb)

1. **Partial objects.** An order fills in field by field with `create_partial`.
2. **Lists.** Invoice lines arrive one at a time with `create_iterable`.
3. **Web demo.** A Gradio page shows extraction live. The cell does launch it, although a comment says to uncomment the line.
4. **Async.** Three people are extracted at the same time.
5. **Providers.** The original runs the same code on OpenAI, Anthropic, Gemini and Groq. The Bedrock copy runs it on Bedrock only.
6. **Speed.** Compares waiting for a whole summary with seeing its first field.

**Takeaway:** streaming does not make the model faster, but users see something sooner.

### 04. Local pipeline
[Bedrock](../notebooks/01_instructor/04_local_pipeline_bedrock.ipynb) · [Original](../notebooks/01_instructor/04_local_pipeline.ipynb)

1. **Setup.** The original connects to Ollama on your machine. The Bedrock copy connects to Bedrock.
2. **Same code.** A `Person` is extracted as before.
3. **Benchmark.** Classifies the sentiment of 20 sample texts and reports accuracy and time. (The introduction mentions 50 examples and a GPT-4o comparison; the code does neither.)
4. **Cost.** Simple monthly arithmetic. The prices are assumptions, so replace them with real ones.
5. **Scaling.** Printed notes on RunPod (original) or Bedrock options (copy).
6. **Personal data.** Extracts and redacts names, emails and more. In the original the data stays on your machine. **In the Bedrock copy it is sent to AWS.**

---

## Part 2: Outlines

Outlines limits what the model may write, so the format comes out right.

### 01. Token constraints
[Bedrock](../notebooks/02_outlines/01_token_constraints_bedrock.ipynb) · [Original](../notebooks/02_outlines/01_token_constraints.ipynb)

1. **The problem.** Asks for JSON in plain words.
2. **Pydantic output.** A support message becomes a `SupportTicket`; priority must be one of four values.
3. **JSON Schema.** The same idea, with a schema written by hand.
4. **Regex.** A small local model (Qwen 0.5B, about 1 GB on first run) produces phone numbers, dates and IDs matching a pattern.
5. **Choice.** The local model can only answer with one of five categories.
6. **Benchmark.** Ten invoices: Outlines against plain prompting, counting how many replies parse.

**Takeaway:** regex and choice need control over each token, which hosted APIs do not give.

A matching format does not mean a true value: a date can fit the pattern and still be invented.

### 02. Pydantic pipeline
[Bedrock](../notebooks/02_outlines/02_pydantic_pipeline_bedrock.ipynb) · [Original](../notebooks/02_outlines/02_pydantic_pipeline.ipynb)

1. **Invoice.** An invoice with line items becomes nested objects.
2. **Deep nesting.** Company → department → employee → address.
3. **Bad input.** A product with price `-2` and quantity `-10`. The rules say neither is allowed.
4. **Enums.** `Literal` fields restrict priority, category and status.
5. **Optional values.** Written as `str | None`, so the field is always present but may be empty.
6. **Batch.** 20 invoices, with total time and speed.
7. **Limitations.** Printed notes.

**About step 3:** Bedrock returns the JSON with the negative numbers, and Pydantic rejects them. The Bedrock copy prints the errors instead of stopping. A saved output of the original shows a strange value (a price of about 0.065), which is what forcing a model to satisfy a rule can produce: valid, but not true.

### 03. Grammars
[Bedrock](../notebooks/02_outlines/03_cfg_codegen_bedrock.ipynb) · [Original](../notebooks/02_outlines/03_cfg_codegen.ipynb)

A **grammar** is a set of rules for what counts as a valid sentence.

1. **Arithmetic** expressions.
2. **SQL** `SELECT`, then with `WHERE`.
3. **Python-style** sums.
4. **A custom query language**: `FIND users WHERE status=active`.
5. **Several queries** in a loop. The "raw prompting fails" line is printed text, not a measurement.
6. **vLLM.** Example code for production serving; it is printed, not run.

This notebook uses only the local model, so it makes **no Bedrock calls**. The output is valid syntax, but a small model can still write the wrong query.

### 04. Vision
[Bedrock](../notebooks/02_outlines/04_vision_structure_bedrock.ipynb) · [Original](../notebooks/02_outlines/04_vision_structure.ipynb)

1. **Invoice image.** `sample.png` becomes an `Invoice` with line items.
2. **Chart image.** An energy-safety chart becomes a title, axis labels and data points.
3. **Comparison.** The same invoice with a plain prompt, then an attempt to parse the reply.
4. **Batch.** Every `invoice_*.jpg` and `bill_*.jpg` sample is processed.

**Takeaway:** images work the same way as text. Check extracted numbers against the picture.

---

## Part 3: DSPy

DSPy builds prompts from a task description, and can improve them using examples and a score.

### 01. Signatures and modules
[Bedrock](../notebooks/06_dspy/01_signatures_modules_bedrock.ipynb) · [Original](../notebooks/06_dspy/01_signatures_modules.ipynb)

Defines a question-answering signature, then runs it with `Predict` (answer directly), `ChainOfThought` (reason first) and `ProgramOfThought` (write and run code). Ends with sentiment classification written two ways: as a class and as a short string.

### 02. Optimizers
[Bedrock](../notebooks/06_dspy/02_optimizers_bedrock.ipynb) · [Original](../notebooks/06_dspy/02_optimizers.ipynb)

1. Builds 40 question-answer examples and splits them into training and test sets.
2. Writes a score: at least 30% of the expected words must appear.
3. Measures the plain program (the **baseline**).
4. `BootstrapFewShot` adds worked examples to the prompt.
5. `MIPROv2` rewrites the instructions and picks examples.
6. Shows what each one changed, then saves and reloads the program.

**Takeaway:** optimizing changes the prompt, not the model.

### 03. RAG pipeline
[Bedrock](../notebooks/06_dspy/03_rag_pipeline_bedrock.ipynb) · [Original](../notebooks/06_dspy/03_rag_pipeline.ipynb)

**RAG** means finding relevant text first, then answering from it. The search here is simple word matching, not a vector database. The notebook builds a basic version, adds a check that the answer uses the context, adds a length warning, searches twice (**multi-hop**), and optimizes it. The two RAG scoring tools are only described here; notebook 10 runs them.

### 04. ReAct agent
[Bedrock](../notebooks/06_dspy/04_react_agent_bedrock.ipynb) · [Original](../notebooks/06_dspy/04_react_agent.ipynb)

An **agent** decides which tool to use, sees the result and decides again. It gets three tools: a fake web search, a calculator and fake weather. You can inspect its steps. The MCP section only prints an example definition.

⚠️ The calculator runs whatever the model writes with Python's `eval`. Keep that out of real applications.

### 05. GEPA
[Bedrock](../notebooks/06_dspy/05_gepa_optimizer_bedrock.ipynb) · [Original](../notebooks/06_dspy/05_gepa_optimizer.ipynb)

**GEPA** studies failures and rewrites the instructions. The notebook applies it to maths problems, compares it with `MIPROv2`, and draws a quality-against-cost chart. **The chart uses made-up points**, not results from your run. It takes 10 to 20 minutes or more.

### 06. Finetuning
[Bedrock](../notebooks/06_dspy/06_finetuning_bedrock.ipynb) · [Original](../notebooks/06_dspy/06_finetuning.ipynb)

**Finetuning** trains a model on your examples. The notebook asks your model 50 questions, saves the answers as `training_data.json`, then *prints* the training and export code for a GPU machine. **It trains nothing.** The accuracy, speed and cost comparisons are fixed example numbers.

### 07. Module catalog
[Bedrock](../notebooks/06_dspy/07_module_catalog_bedrock.ipynb) · [Original](../notebooks/06_dspy/07_module_catalog.ipynb)

A short demo of each module.

| Module | Demo |
|---|---|
| `Module` | Writes a quiz question, then answers it |
| `Predict`, `ChainOfThought`, `ProgramOfThought` | Capital city, a puzzle, a percentage |
| `Flex` | Shows its own editable code |
| `BestOfN` | Tries three times and keeps the best |
| `Refine` | Retries with feedback (a short tagline) |
| `MultiChainComparison` | Merges three estimates |
| `Parallel` | Runs questions at the same time |
| `ReAct`, `ReActV2`, `CodeAct` | Agents comparing city populations |
| `RLM` | Writes code to search a passage |

Several are marked experimental or deprecated, and some run code in a sandbox that needs Deno.

### 08. Embeddings
[Bedrock](../notebooks/06_dspy/08_embeddings_bedrock.ipynb) · [Original](../notebooks/06_dspy/08_embeddings.ipynb)

An **embedding** is a list of numbers representing meaning. Shows a hosted model (OpenAI, 1536 numbers; Amazon Titan in the copy, 1024), a local model, and your own function. Then shows that two cat sentences are closer to each other than to a finance sentence.

### 09. Optimizer catalog
[Bedrock](../notebooks/06_dspy/09_optimizer_catalog_bedrock.ipynb) · [Original](../notebooks/06_dspy/09_optimizer_catalog.ipynb)

Runs many optimizers on the same question-answer task.

| Group | Optimizers |
|---|---|
| Add examples | `LabeledFewShot`, `KNN`, `KNNFewShot`, `BootstrapFewShot`, `BootstrapRS` |
| Rewrite instructions | `InferRules`, `COPRO`, `SIMBA`, `MIPROv2`, `GEPA` |
| Combine programs | `Ensemble` |
| Train the model | `BootstrapFinetune`, `BetterTogether` |

`GEPA` is set up but not run, and the two training optimizers are not run either.

⚠️ The `MIPROv2` cell says **"NOT EXECUTED", but it does run** a full optimization with many paid calls. Comment out the `compile` line if you do not want that.

### 10. Adapters and evaluation
[Bedrock](../notebooks/06_dspy/10_adapters_evaluation_bedrock.ipynb) · [Original](../notebooks/06_dspy/10_adapters_evaluation.ipynb)

An **adapter** decides how the prompt is written and the reply is read: markers (`ChatAdapter`), tags (`XMLAdapter`), JSON (`JSONAdapter`) or two steps (`TwoStepAdapter`). The second half scores answers by exact match, by meaning (`SemanticF1`), by coverage and support from sources (`CompleteAndGrounded`), and over a whole test set (`Evaluate`).

### 11. Primitives and tools
[Bedrock](../notebooks/06_dspy/11_primitives_tools_bedrock.ipynb) · [Original](../notebooks/06_dspy/11_primitives_tools.ipynb)

Tours the data types: `Example`, `Prediction`, `Image` (reads a value from a chart), `Audio` (creates a tone; the model call is commented out), `Code`, `History`, `Tool` and `ToolCalls`. Then the tools: search by embeddings, `ColBERTv2` (needs a server; not queried) and a safe Python sandbox.

### 12. GEPA deep dive
[Bedrock](../notebooks/06_dspy/12_gepa_deep_dive_bedrock.ipynb) · [Original](../notebooks/06_dspy/12_gepa_deep_dive.ipynb)

The task has a **hidden rule**: answers must be written as `1-0-5-6-9`, which the prompt never says. GEPA has to learn this from the feedback in the score. The notebook measures the baseline, runs GEPA, then shows the new instructions, examples, statistics and a before-and-after chart.

**Takeaway:** the feedback text is the most important thing you write. GEPA optimizes exactly what your score rewards, even if the score is wrong.

---

## Before you run

- **Sign in:** `aws sso login --profile <your profile>`, then restart the kernel.
- **Cost:** notebooks 02, 05, 09 and 12 in DSPy make by far the most calls.
- **Testing status:** the Bedrock copies have not all been run from start to finish.

| Message | What it means | What to do |
|---|---|---|
| `ℹ️ Could not look up the model...` | Your role cannot read the profile | Nothing, or set `BEDROCK_BASE_MODEL` in `.env` |
| `getaddrinfo failed` / `Could not connect` | Network or VPN problem | Check the connection and rerun |
| `Token has expired` | SSO session ended | Sign in again |
| `AccessDeniedException` on a model call | Your role lacks access to that model | Ask your AWS administrator |
| `ValidationError` | The reply broke a Pydantic rule | Check the input and the rule |
