# SciMeld

SciMeld orchestrates tools for scientific tasks. The package also includes ReAct, Reflexion, and SciToolAgent baselines.

## How SciMeld works

![SciMeld workflow with a planner, tool executor, and reviewer](asset/main.png)

1. The planner decomposes the question, retrieves relevant tools using their descriptions and typed inputs and outputs, and builds a task graph with dependencies and screening conditions.
2. The executor binds tool arguments to the supplied inputs or validated intermediate results. It runs independent, ready steps in parallel.
3. The reviewer checks tool outputs and updates screening conditions. SciMeld stops branches that fail screening and repairs failed parts of the graph while retaining valid results.

Each role can reuse procedures verified earlier in the same task. SciMeld returns the final answer and records the execution trace.

## Quick start

Requires Python 3.10 or later.

```bash
python -m pip install .
scimeld-demo --method all --trace-dir runs/demo
```

The offline demo runs all four methods and saves a JSON trajectory for each.

## Use your own tools

Use `ToolCatalog` to register tool contracts and handlers. Call `scimeld.run()` with a question, a catalog, and a model client. SciMeld and SciToolAgent also take an `Embeddings` adapter. `OpenAICompatible` connects to hosted or local model endpoints.

The available methods are `scimeld`, `react`, `reflexion`, and `scitoolagent`. SciMeld accepts the ablations `wo-exp`, `wo-parallel`, `wo-early-stop`, `wo-local-repair`, and `wo-all` through the `scimeld_ablation` option.

## Baselines

ReAct, Reflexion, and SciToolAgent are included. [Reflexion](https://github.com/noahshinn/reflexion) uses a ReAct actor, self-evaluation, and task-local reflections. Set `max_trials` to bound the number of attempts.

Additional baselines are available in their upstream repositories.

- [ChemCrow](https://github.com/ur-whitelab/chemcrow-public)
- [CACTUS](https://github.com/pnnl/cactus)
- [LLMCompiler](https://github.com/SqueezeAILab/LLMCompiler)

## License

[MIT](LICENSE). The SciToolAgent baseline adapts code from the [upstream SciToolAgent repository](https://github.com/HICAI-ZJU/SciToolAgent/tree/ac1cf19fcef84e69f149db6da424afe4e9b2f11f), copyright 2024 Jing Yu.
