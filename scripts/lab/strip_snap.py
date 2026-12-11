"""strip_snap.py OUT LABEL SOURCE.json ENVFILE : rewrite every bullet of a finished playbook as a general
rule with the numbers removed (one LLM call per bullet, fixed instruction below), and write
OUT/study/LABEL/snapshots/stripped.json. Same bullets, same order and ids; only the wording changes.
Every request and reply is kept in snapshots/stripped-record.json."""
import json, re, sys
from pathlib import Path
from rsi_ml.rsi.llm import OpenRouterLLM, load_api_key
from rsi_ml.rsi.cli import MAX_API_USD

SYSTEM = """You rewrite one bullet of a playbook about choosing training settings.

Rewrite the bullet as a general rule. Keep what it recommends and when. Remove every specific
number: no setting values, no layer sizes or architectures, no timings, no counts. Say every
quantity in words, as a direction or a comparison. Do not add advice that the bullet does not
contain, and do not drop a recommendation it makes. At most 40 words.

Reply format: exactly one JSON object and nothing else: {"text": "<the rewritten bullet>"}
"""
out, label, source, env = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
study = out / "study" / label
pb = json.loads(source.read_text())
llm = OpenRouterLLM(api_key=load_api_key(env), ledger=out / "api-ledger.jsonl", max_usd=MAX_API_USD)
bullets, record = [], []
for b in pb["bullets"]:
    messages = [{"role": "user", "content": json.dumps({"bullet": b["text"]})}]
    text, tries = None, []
    for attempt in range(8):
        reply = llm(SYSTEM, messages, label=f"strip-{label}-{b['id']}")
        tries.append(reply.text)
        try:
            cand = " ".join(str(json.loads(reply.text)["text"]).split())
        except Exception:
            cand = ""
        digits = re.findall(r"\S*\d\S*", re.sub(r"(?i)\bF1\b", "", cand))
        if cand and not digits and len(cand.split()) <= 40:
            text = cand; break
        why = "it is not the required JSON" if not cand else (f"it still contains numbers: {digits}" if digits else f"it has {len(cand.split())} words; the limit is 40")
        messages = messages[:1] + [{"role": "assistant", "content": reply.text}, {"role": "user", "content":
            f"CHECK FAILED: {why}. Reply again with the corrected JSON object."}]
    if text is None:
        raise SystemExit(f"could not strip {b['id']}: {tries[-1][:200]}")
    bullets.append({"id": b["id"], "text": text})
    record.append({"id": b["id"], "original": b["text"], "stripped": text, "replies": tries})
    print(b["id"], "|", text)
(study / "snapshots").mkdir(exist_ok=True)
snap = {"bullets": bullets, "next_id": pb.get("next_id", len(bullets) + 1), "version": pb.get("version"),
        "finished": True, "stripped_from": str(source)}
(study / "snapshots" / "stripped.json").write_text(json.dumps(snap, indent=2))
(study / "snapshots" / "stripped-record.json").write_text(json.dumps({"system": SYSTEM, "model": llm.metadata(), "bullets": record}, indent=2))
