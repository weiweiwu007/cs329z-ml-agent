# Luna response-format repair before pilot training

The first synthetic selector check made one billed API call and failed before any
optimization run started. Its raw reply used a Python constructor inside a JSON
string, rather than the required nested JSON object. The provider charge was
$0.000616175 and remains in the pilot's shared $25 ledger. Original context, raw
reply, usage and failure receipts remain under
`provenance/api_roles_preflight`; the pre-repair source is archived separately.

The installed DSPy JSON adapter asked for a “valid Python Selection,” which made
the response contract ambiguous. The V2 adapter now specifies an explicit nested
JSON object and schema, and strictly validates that representation. It does not
evaluate Python text, accept constructor strings or make hidden repair calls.
The selector, proposer and analyst use the same repaired contract in every arm.

Under the user's instruction to make the integration work, repeat the three
synthetic role checks once after this correction. This makes four typed
compatibility calls in total if all three pass, rather than the three initially
planned. Preserve the repeat in `provenance/api_roles_preflight_json_contract`
and charge the same ledger. Stop on another failure; do not automatically repeat.
The fixtures do not enter research memory or consume model-training trials.

The five-search scope, starting model, dataset, training/API ceilings, A–D
methods, evaluation and raw artifact retention remain as approved. This repair
happens before training, so no experimental run mixes adapter versions. Freeze
the corrected source hashes and successful compatibility receipts at launch.
