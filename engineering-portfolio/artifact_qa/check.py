"""Deterministically review engineering capacity tables; no LLM or network."""

import csv
import json
import sys

FIELDS = (
    "scenario",
    "rps",
    "duration_s",
    "requests",
    "bytes_per_request",
    "storage_bytes",
    "worker_rps",
    "workers",
)


def review(file):
    reader = csv.DictReader(file)
    if tuple(reader.fieldnames or ()) != FIELDS:
        raise ValueError("invalid CSV header")
    findings = []
    seen = set()
    for row in reader:
        line = reader.line_num
        if None in row or any(v is None for v in row.values()):
            raise ValueError(f"malformed row {line}")
        name = row["scenario"].strip()
        if not name or name in seen:
            raise ValueError(f"missing or duplicate scenario at row {line}")
        seen.add(name)
        values = {k: int(row[k]) for k in FIELDS[1:]}
        if any(v <= 0 for v in values.values()):
            raise ValueError(f"nonpositive metric at row {line}")

        def flag(rule, severity, observed, expected, fix, *, scenario=name, row_number=line):
            findings.append(
                dict(
                    scenario=scenario,
                    row=row_number,
                    rule=rule,
                    severity=severity,
                    observed=observed,
                    expected=expected,
                    recommendation=fix,
                )
            )

        requests = values["rps"] * values["duration_s"]
        if values["requests"] != requests:
            flag(
                "request_total",
                "high",
                values["requests"],
                requests,
                "Multiply requests/sec by duration in seconds",
            )
        storage = requests * values["bytes_per_request"]
        if values["storage_bytes"] != storage:
            flag(
                "storage_units",
                "high",
                values["storage_bytes"],
                storage,
                "Use recomputed requests times bytes/request",
            )
        workers = (values["rps"] + values["worker_rps"] - 1) // values["worker_rps"]
        if values["workers"] < workers:
            flag(
                "under_capacity",
                "critical",
                values["workers"],
                workers,
                "Provision at least the computed worker count before adding headroom",
            )
    if not seen:
        raise ValueError("empty capacity table")
    return findings


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m artifact_qa.check <capacity.csv>")
    try:
        with open(sys.argv[1], newline="", encoding="utf-8") as file:
            findings = review(file)
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2) from error
    print(json.dumps(findings, indent=2))
    raise SystemExit(1 if findings else 0)


if __name__ == "__main__":
    main()
