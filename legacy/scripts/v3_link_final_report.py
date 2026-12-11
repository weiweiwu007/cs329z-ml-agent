"""Add local supplement links to the completed V3 combined report."""

import argparse
import json
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

TASKS = {"covertype":"Covertype · MLP", "cifar100":"CIFAR-100 · CNN", "sst2":"SST-2 · Transformer"}
STUDY = "v3-plan-screen-20261123"
PROTOCOL = "3c4b8354e93b4c29a3cdcae9e048a1c1691c4f6b5a90626014f3f6211f5e18b0"
MARKER = "<!-- V3 local final navigation -->"


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        items = dict(attrs)
        if "id" in items:
            require(items["id"] not in self.ids, f"Duplicate section ID {items['id']}")
            self.ids.add(items["id"])
        if tag in {"a", "img"}:
            self.targets.append(items["href" if tag == "a" else "src"])


def one(text, before, after):
    require(text.count(before) == 1, f"Missing or repeated report section {before[:70]}")
    return text.replace(before, after, 1)


def add_sections(html, report):
    title = "</h1>"
    links = " · ".join(f'<a href="#{task}">{escape(label)}</a>' for task,label in TASKS.items())
    nav = ('<nav aria-label="Report sections"><p>' + links
           + ' · <a href="#contrasts">Design comparisons</a> · <a href="#screening">Screening decisions</a>'
           + ' · <a href="#evidence">Data and verification</a></p></nav>')
    html = one(html, title, title + MARKER + nav)
    for task, label in TASKS.items():
        html = one(html, f"<h2>{escape(label)}</h2>", f'<h2 id="{task}">{escape(label)}</h2>')
        needle = f'<a href="{task}-seeds.png">Individual seeds</a>'
        if (report.parent / task / "index.html").is_file():
            html = one(html, needle, needle + f' · <a href="../{task}/index.html">Task report</a>')
    start = '<p><a href="runs.csv">'
    supplements = """
<section id="contrasts"><h2>Which design choice changed model performance?</h2>
<p>Each comparison changes one feature of the workflow. The plot shows the difference in final validation score for each matched seed and the mean across three seeds.</p>
<img src="design-contrasts.png" alt="Paired validation-score differences from updating the plan or screening candidates on each task">
<p><a href="design-contrasts.png">Open figure</a> · <a href="design-contrasts.pdf">Vector PDF</a> · <a href="paired-seeds.csv">Paired values by seed</a> · <a href="later-round-gains.csv">Gains after the first round</a></p></section>
<section id="screening"><h2>What did the halfway screen select?</h2>
<p><a href="screening.md">Screening results across all tasks</a> · <a href="screening_rounds.csv">Round-by-round decisions and outcomes</a></p>
<h3>One CIFAR-100 decision</h3>
<p>At epoch 50, workflow C chose which candidate to keep. Workflow A trained both candidates through epoch 100, allowing their final scores to be compared.</p>
<img src="../behavior/cifar100-seed2-screening.png" alt="The halfway leader finished second in CIFAR-100 seed 2, round 1">
<p><a href="../behavior/cifar100-seed2-screening.png">Open figure</a> · <a href="../behavior/cifar100-seed2-screening.pdf">Vector PDF</a> · <a href="../behavior/cifar100-seed2-screening.csv">Per-epoch accuracy</a> · <a href="../behavior/cifar100-seed2-screening.sources.json">Source files and score checks</a></p></section>
<h2 id="evidence">Data and verification</h2>
<p><a href="provenance.json">Report inputs and source hashes</a> · <a href="../../supervision/final-audit.json">Final raw-output audit</a></p>
"""
    return one(html, start, supplements + start)


def check_links(html, report, root):
    parser = Links()
    parser.feed(html)
    for target in parser.targets:
        parts = urlsplit(target)
        require(not parts.scheme and not parts.netloc and not parts.path.startswith("/"),
                f"Expected a portable local target: {target}")
        if parts.path:
            path = (report/parts.path).resolve()
            require(path.is_relative_to(root) and path.is_file() and path.stat().st_size > 0,
                    f"Missing local target: {target}")
        if parts.fragment:
            require(not parts.path and parts.fragment in parser.ids, f"Unknown section: {target}")
    return len(parser.targets)


def finalize(root):
    root = root.resolve()
    report = root / "reports/combined"
    required = {f"{task}/seed-{seed}/{arm}" for task in TASKS for seed in (1,2,3) for arm in "ABCD"}
    outcome = json.loads((root/"supervision/outcome.json").read_text())
    require(outcome["all_complete"] is True and outcome["completed"] == outcome["expected"] == len(required),
            "All 36 searches must be complete")
    audit = json.loads((root/"supervision/final-audit.json").read_text())
    require(audit["study"] == STUDY and audit["protocol_hash"] == PROTOCOL
            and audit["audit_passed"] is True and not audit["errors"] and set(audit["checks"]) == required,
            "The final audit must cover all 36 searches and pass")
    provenance = json.loads((report/"provenance.json").read_text())
    require(provenance["study_id"] == STUDY and provenance["protocol_hash"] == PROTOCOL
            and provenance["report_scope"] == "study" and set(provenance["receipt_sha256"]) ==
            {f"runs/{run}/summary.json" for run in required},
            "Combined report does not cover the audited study")
    index = report/"index.html"
    original = index.read_text()
    html = original if MARKER in original else add_sections(original, report)
    from v3_fair_speed import write_appendix
    write_appendix(root, report, audit, TASKS)
    appendix_link = '<a href="fair-speed.html">Half-budget gains and time to first improvement</a>'
    if appendix_link not in html:
        heading = '<h2 id="evidence">Data and verification</h2>'
        html = one(html, heading, heading + '<p>' + appendix_link + '</p>')
    n = check_links(html, report, root)
    check_links((report/"fair-speed.html").read_text(), report, root)
    if html != original:
        with NamedTemporaryFile(mode="w",dir=report,prefix=".index-",delete=False) as temp:
            temp.write(html)
            path = Path(temp.name)
        try:
            path.chmod(index.stat().st_mode & 0o777)
            path.replace(index)
        finally:
            path.unlink(missing_ok=True)
    print(f"{index}  ({n} local links and images checked)")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts",required=True,type=Path,help="Local study artifact directory")
    args=parser.parse_args()
    try:
        finalize(args.artifacts)
    except (FileNotFoundError, KeyError, ValueError) as error:
        parser.exit(1, f"Final navigation is waiting: {error}\n")
