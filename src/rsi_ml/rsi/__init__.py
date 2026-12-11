"""Self-improving agent loop: proposer -> checker -> trainer -> analyzer -> updater.

Design record: docs/RSI_WORKFLOW_DESIGN_20261204.md. The barebone agent is this loop with an
empty playbook and no updater. Layout follows the CS 329Z HW1 agent: protocol (reply format),
checker (validation before execution), session (bounded loop with error feedback).
"""
