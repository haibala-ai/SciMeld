"""One task entry point for SciMeld and its baselines."""

from contextlib import nullcontext

from .baselines.react.runtime import run_react
from .baselines.reflexion.runtime import run_reflexion
from .baselines.scimeld.assets import public_asset_scope
from .baselines.scimeld.knowledge import ToolKnowledge
from .baselines.scimeld.runtime import run_scimeld
from .baselines.scitoolagent.retrieval import GraphRetriever
from .baselines.scitoolagent.runtime import run_scitoolagent
from .execution import CODE_VALIDATOR
from .interfaces import local_schema


def run(method, question, *, catalog, client, trace_dir, embedding=None, invoke=None,
        annotations=None, retrieval_graph=None, asset_root=None, code_validator=None,
        **task_options):
    """Run one public task. The caller supplies tool contracts and implementations."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("A nonempty question is required")
    if task_options.get("answer_schema") is not None:
        local_schema(task_options["answer_schema"])
    if method not in {"react", "reflexion", "scitoolagent", "scimeld"}:
        raise ValueError(f"Unknown algorithm: {method}")
    if method in {"scimeld", "scitoolagent"} and embedding is None:
        raise ValueError(f"{method} requires a caller-supplied embedding client")
    if method != "scimeld" and task_options.get("scimeld_ablation", "full") != "full":
        raise ValueError("Ablations apply only to SciMeld")
    if method != "scimeld":
        task_options.pop("scimeld_ablation", None)
    common = dict(catalog=catalog, client=client, invoke=invoke or catalog.invoke,
                  trace_dir=trace_dir, **task_options)
    if method == "react":
        return run_react(question, **common)
    if method == "reflexion":
        return run_reflexion(question, **common)
    if method == "scitoolagent":
        retriever = GraphRetriever(catalog, embedding, graph=retrieval_graph)
        return run_scitoolagent(question, retriever=retriever, **common)
    knowledge = ToolKnowledge(catalog, embedding, annotations=annotations)
    if common.get("files") and asset_root is None:
        raise ValueError("SciMeld file attachments require asset_root")
    token = CODE_VALIDATOR.set(code_validator)
    try:
        with public_asset_scope(asset_root) if asset_root is not None else nullcontext():
            return run_scimeld(question, knowledge=knowledge, **common)
    finally:
        CODE_VALIDATOR.reset(token)
