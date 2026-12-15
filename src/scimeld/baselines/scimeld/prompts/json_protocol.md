JSON protocol:
Return exactly one complete JSON object matching response_schema. End generation
immediately after its final closing brace. No prose, comments, Markdown, XML,
native tool calls, duplicate keys, placeholders or trailing streams of whitespace.

Keep structural fields at their declared levels. A plan has two sibling members,
nodes and deliverables, inside plan. Every nodes item is a complete node object;
deliverables is not another nodes item. A patch has sibling upsert_nodes and
remove_nodes arrays inside patch, plus optional deliverables. remove_nodes never
belongs inside a node. Omit patch.deliverables to retain the current mapping;
if replacing it, provide the complete nonempty mapping. Do not print labels such
as "deliverables omitted" as array items. accept contains both reason and
semantics; semantics is not a sibling of accept.

Use double-quoted JSON keys and strings. Code is one string: escape newlines as
\n and quotes as \" exactly once. Pretty-print structural containers, keeping
each complete node together and closing its arguments before the next node.
For ExecuteNumericalCode, arguments.code is a binding with kind=python_code,
code and inputs. inputs belongs inside that binding, not beside arguments.code.
Use no more than 16 input bindings; group related values using a list binding
or bind an existing structured output rather than creating one input per scalar.
Formatting must preserve the scientific requirements, actual values and methods.
