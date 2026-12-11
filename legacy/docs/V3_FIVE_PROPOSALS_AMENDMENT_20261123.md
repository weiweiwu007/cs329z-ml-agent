# Proposed V3 amendment: two more replies after an invalid planning batch

**This document records a proposed change. The original protocol and the three rejected replies remain intact.** To activate it, the project owner must explicitly approve this amendment in the conversation. The operator must archive the verbatim approval with its source message reference, this document's SHA-256, and the recovery script's SHA-256 before running the tool.

| Decision | Value |
|---|---|
| Study | v3-plan-screen-20261123 |
| Frozen protocol, canonical SHA-256 | 3c4b8354e93b4c29a3cdcae9e048a1c1691c4f6b5a90626014f3f6211f5e18b0 |
| Previously allowed planning requests | Up to 3 per batch |
| Proposed limit | Up to 5 per batch, stopping at the first valid reply |
| Scope | All three tasks and all declared training seeds. All shared/fixed batches, including the common opening round, and every adaptive B or D batch. Apply the same eligibility and recovery rules independently of measured scores. |
| Eligibility | Three consecutive archived invalid replies. Each has a complete request, an explicit rejection reason, and received model text. No accepted result, unresolved/lost reply, provider outage or unresolved budget event. |
| Experimental change | Only the maximum number of invalid-reply repairs. Affected batches receive at most two additional Luna decisions, independently reserved and charged. The recorded validation feedback grows by the preceding rejection exactly as before. |
| Other conditions | Use the original frozen task, seed, input evidence, shared first-round pairing, policy, validator, Luna API routing and settings, pricing guard, USD ceiling, global ledger, per-planner call cap, and transient provider retry behavior. |
| Hold after five | Preserve all five replies and stop. There is no model substitution, hand-authored proposal, forced selection, copy from another seed, or budget reset. |
| Reporting | Label the amendment, time and affected batches. Count new calls, elapsed time and spend. Report original-rule failures even when a later reply succeeds. |
| Existing outputs | Preserve valid plans and all prior model outcomes. Resume using only a durably accepted batch. This utility launches no GPU experiment. |
| Trigger observed | CIFAR-100 fixed plan, seed 3, round 7. Replies 1 and 2 duplicated a configuration. Reply 3 combined AdamW with nonzero SGD momentum. |

The additional replies are operationally small but change which candidate batches can enter the study. Prior results are preserved and disclosed. More successful planning or a particular ranking is not guaranteed. The existing USD ceiling is unchanged.

The separate signed-off approval receipt is JSON. Its required fields are `decision` = `approve`, `scope` = `all_v3_fixed_and_adaptive_batches`, `max_requests` = 5, `protocol_hash`, `amendment_sha256`, `script_sha256`, `approved_at` (timezone-aware), `source_message` (traceable user-message reference), and `verbatim_user_approval`. It is an operator record of explicit user authorization, not an automatic signature or proof of the user's identity.
