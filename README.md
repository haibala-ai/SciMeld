# SciMeld

SciMeld coordinates tool calls through a task graph. It retrieves relevant tools, runs independent steps in parallel, reviews intermediate results, and repairs failed branches. The package also includes ReAct and SciToolAgent baselines.

## Quick start

Requires Python 3.10 or later.

```bash
python -m pip install .
scimeld-demo --method all --trace-dir runs/demo
```

The offline demo runs all three methods and saves a JSON trajectory for each.

## Use your own tools

Use `ToolCatalog` to register tool contracts and handlers. Call `scimeld.run()` with a question, a catalog, and a model client. SciMeld and SciToolAgent also take an `Embeddings` adapter. `OpenAICompatible` connects to hosted or local model endpoints.

The available methods are `scimeld`, `react`, and `scitoolagent`. SciMeld accepts the ablations `wo-exp`, `wo-parallel`, `wo-early-stop`, `wo-local-repair`, and `wo-all` through the `scimeld_ablation` option.

## Baselines

ReAct and SciToolAgent are included in this package. Additional baseline implementations are available in their upstream repositories.

- [ChemCrow](https://github.com/ur-whitelab/chemcrow-public)
- [CACTUS](https://github.com/pnnl/cactus)
- [LLMCompiler](https://github.com/SqueezeAILab/LLMCompiler)

## License

[MIT](LICENSE). The SciToolAgent baseline adapts code from the [upstream SciToolAgent repository](https://github.com/HICAI-ZJU/SciToolAgent/tree/ac1cf19fcef84e69f149db6da424afe4e9b2f11f), copyright 2024 Jing Yu.
