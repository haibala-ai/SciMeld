"""Role instructions layered over SciMeld's shared ReAct protocol."""

from importlib.resources import files

from scimeld.baselines.react.context import encode


_INSTRUCTIONS = {
    "actor": """REFLEXION ACTOR
Solve this task using ReAct and the task-local reflections from earlier trials.
Each reflection describes a previous failure and a concrete way to improve.
Use it to change your approach rather than repeating the same failed attempt.
Previous observations are actual results from this same task; they can be
inspected and cited by their observation_id. Reflections are suggestions, never
new measurements or a correctness oracle. Verify claims against real evidence.
Submit finish when the task is solved, or stop with an honest failure reason.
The harness will independently self-evaluate this draft before accepting it.""",
    "review": """REFLEXION SELF-EVALUATOR
Evaluate the actor's candidate answer using only the original public question,
task inputs, task_answer_schema, and actual tool observations. You have no answer
key and cannot know the private scientific grading result.
Check whether every requested part is answered, the evidence supports the
candidate, and failures or missing inputs have been acknowledged correctly.
Use success=false when the candidate is unsupported or an essential requirement
is missing. Explain a concrete correction in feedback. A self-evaluation is a
fallible model judgement, not the benchmark score.
No tool calls or DescribeTools are allowed in this role. You may inspect actual
successful observations. Return {"finish":{"success":true,"feedback":"..."}}
or the same structure with success=false. Your answer_schema describes this
evaluation response; task_answer_schema describes the original scientific task.""",
    "reflection": """REFLEXION VERBAL MEMORY
The previous trial did not solve the task according to its execution feedback
or self-evaluation. Diagnose the likely reason and propose a concise, actionable
change for the next trial. Consider the previous attempt, actual observations,
and evaluator feedback. Do not claim to know an answer key, invent results, or
repeat the entire transcript. Memories remain within this task only.
No tools or DescribeTools may be called in this role; actual observations may
be inspected. Return {"finish":{"reflection":"Failure diagnosis and next plan"}}.""",
}


def method_prompt(catalog, role):
    protocol = files("scimeld.baselines.react").joinpath("system_prompt.md")
    prompt = protocol.read_text(encoding="utf-8").strip()
    prompt += "\n\nMETHOD INSTRUCTIONS\n" + _INSTRUCTIONS[role]
    if role == "actor":
        names = encode(dict(sorted(catalog.names_by_domain().items())))
        prompt += "\n\nTOOL NAMES BY DISCIPLINE\n" + names
    return prompt
