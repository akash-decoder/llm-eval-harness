# Engineering artifact QA

A deterministic reviewer for CSV capacity models. Includes an intentionally flawed synthetic draft, a corrected version, a review memo and a corrected presentation outline.

From portfolio root:
    python -m artifact_qa.check artifact_qa/flawed.csv
    python -m artifact_qa.check artifact_qa/capacity.csv

Exit 1 means findings; exit 0 means no rule violations; exit 2 means malformed input or file error. Passing the rules does not certify the design: the model omits burstiness, storage overhead, redundancy, network latency and empirical worker benchmarks. See [review memo](review.md).
