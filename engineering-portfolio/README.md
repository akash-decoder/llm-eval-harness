# Engineering review portfolio

Three independent, runnable learning projects focused on engineering deliverables and review. All data and scenarios are synthetic. Initial materials were generated with AI assistance; they are demonstrations, not client engagements or evidence of production employment.

| Project | Deliverables |
| --- | --- |
| [Review API](review_api/) | REST service, architecture decisions, API contract, tests |
| [Migration lab](migration_lab/) | Transactional migration, verification, rollback, operational runbook |
| [Artifact QA](artifact_qa/) | Capacity-model checks, flawed and corrected engineering artifacts, severity-ranked review |

## Run locally

Python 3.11+; no third-party dependencies. From this directory:

    python -m unittest discover -s tests -v
    python -m artifact_qa.check artifact_qa/capacity.csv
    python -m migration_lab.demo

For the API, set REVIEW_API_TOKEN to a long random value in your shell, then run:

    python -m review_api.server

It binds only to 127.0.0.1:8080. See the API contract for example requests. The implementation is intentionally a local lab, not a hardened public service.

## Study checklist

Explain why the service uses a modular monolith, what an API contract guarantees, how a failed migration is rolled back, and why a capacity spreadsheet with inconsistent units can lead to an unsafe engineering decision. Run and modify the tests yourself before describing the work in interviews.
