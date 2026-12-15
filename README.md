# SciMeld

SciMeld orchestrates tool calls through a task graph. A planner decomposes the request and retrieves tools by semantic relevance and typed input and output ports. The executor schedules independent branches, and a reviewer validates results and screening decisions. When a node fails, local repair can revise its affected subgraph while reusing still-valid observations. Role-specific procedural experience is scoped to a task.

This package contains the method described as **SciMeld** in the paper and developed as **SciMas** in SciToolFlow. It also includes the ReAct and SciToolAgent baselines implemented in SciToolFlow. All three accept caller-supplied tools and produce JSON trajectories.

## Run the offline example

Use Python 3.10 or later. Run these commands from this directory.

```bash
python -m pip install .
scimeld-demo --method all --trace-dir runs/demo
```

The demo uses two small arithmetic callbacks and scripted model replies. Each algorithm should return `{"result": 18}` and the path to its trajectory. This example checks execution and integration without requiring credentials or model weights.

## Use your own model and tools

The four public interfaces are `ToolCatalog`, `Embeddings`, `OpenAICompatible` and `run`. The example below reuses the demo's two callbacks to show how to replace the scripted generation and embeddings with a model service. `base_url` points at the service's OpenAI-compatible `/v1` endpoint.

```python
import os

from scimeld import Embeddings, OpenAICompatible, run
from scimeld.demo import ANSWER, QUESTION, VALUES, sample_catalog

with OpenAICompatible(
    os.environ["MODEL_API_BASE"],
    os.environ["GENERATION_MODEL"],
    api_key=os.environ.get("MODEL_API_KEY"),
    embedding_model=os.environ["EMBEDDING_MODEL"],
) as client:
    result = run(
        "scimeld",
        QUESTION,
        inputs=VALUES,
        answer_schema=ANSWER,
        catalog=sample_catalog(),
        client=client,
        embedding=Embeddings(
            client.embed,
            dimension=int(os.environ["EMBEDDING_DIMENSION"]),
            model=os.environ["EMBEDDING_MODEL"],
        ),
        trace_dir="runs/custom",
        max_model_requests=30,
        task_timeout=120,
    )

print(result["status"], result.get("final_answer"), result["trace_path"])
```

- Register each tool with a description, an object input schema, and an output schema. A handler receives `arguments`, `files`, and `timeout` and returns a JSON value. To use your own dispatcher, pass `invoke(name, arguments, *, files, timeout)` returning a status and output envelope. The dispatcher is responsible for enforcing timeouts and for the execution environment of its tools. SciMeld schedules locally registered callbacks in threads and exposes cancellation signals for adapters that support them.
- Add `dataflow.inputs` entries with a `parameter` and `concept`. Add `dataflow.outputs` entries with a field `path` and `concept`. SciMeld compares output schemas to input schemas and uses these concepts to find possible connections. The graph and vectors are built from the registered contracts at runtime. Use `ToolKnowledge` or `GraphRetriever` directly when you want to reuse an index across tasks.
- Choose `react` for names-first ReAct tool discovery. It requires no embedding service. Choose `scitoolagent` for semantic seed retrieval, graph expansion, and role-based execution. Provide a `retrieval_graph` if you already have a graph represented as adjacency lists of `[relation, target]` pairs.
- A custom generation client can implement `request(messages, *, max_tokens, timeout, response_schema=None)` and return the decision in a `text` field. Both hosted models and local OpenAI-compatible services work through the same adapter. Structured responses can be enabled explicitly where the endpoint supports them.
- File inputs for SciMeld require a caller-supplied directory containing `assets/` and `asset_manifest.json`, with a SHA-256 entry under `files` for each attachment. Pass the directory as `asset_root` and the selected file paths as `files`. Optional numerical code bindings require a caller-provided `code_validator` and a separate execution adapter.

## SciMeld ablations

Pass the variant as `scimeld_ablation` to `run("scimeld", ...)`.

| Variant | Intervention |
|---|---|
| `full` | Enable all components |
| `wo-exp` | Disable task-local procedural experience |
| `wo-parallel` | Execute tools serially in stable graph order |
| `wo-early-stop` | Record candidate screening decisions and execute screened-out branches |
| `wo-local-repair` | Disable graph refinement and local repair |
| `wo-all` | Disable experience, parallel execution, early stopping, graph refinement, local repair, and scientific review |

The configuration and prompts live with each algorithm in `src/scimeld/baselines/`. The package records model decisions, tool observations, graph revisions, and resource counts in the trajectory.

## Release contents

The source tree contains the orchestration algorithms, prompts, schemas, adapter interfaces, and the offline example. The benchmark task files, reference answers, evaluator, scientific tool implementations, fixed tool catalog and indexes, and run archives stay in their source project. The public run interface takes a question, tool contracts, and model clients directly.

| Baseline | Source |
|---|---|
| ReAct | Included. Names-first discovery and a bounded decision loop |
| SciToolAgent | Included. Adapted from [HICAI-ZJU/SciToolAgent](https://github.com/HICAI-ZJU/SciToolAgent/tree/ac1cf19fcef84e69f149db6da424afe4e9b2f11f) with an externally supplied graph and embeddings |
| ChemCrow | Upstream reference at [ur-whitelab/chemcrow-public](https://github.com/ur-whitelab/chemcrow-public/tree/e7ebd5193334ac1d8dea137b635721c7cb470d33) |
| CACTUS | Upstream reference at [pnnl/cactus](https://github.com/pnnl/cactus/tree/21846395564ce143a3162591263602c57ec2ddaf) |

SciToolFlow's local ChemCrow and CACTUS copies are upstream reference checkouts. The workspace has no integrated Reflexion or LLMCompiler baseline to export. The public package therefore installs three execution methods, including SciMeld.

SciToolAgent is available under the MIT License, copyright 2024 Jing Yu. The license for this distribution is in [LICENSE](LICENSE).
