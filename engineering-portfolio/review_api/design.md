# Technical design: engineering findings service

Status: proposed architecture + local prototype. Assumptions are hypothetical.

## Requirements and acceptance
- A reviewer can submit a severity, artifact reference, evidence and recommendation; an invalid payload returns 400.
- Authorized reviewers can retrieve the 100 newest findings; unauthenticated access returns 401.
- Findings survive restart of the process if the same SQLite file is used.
- No credentials in source; never expose this prototype directly to the internet.

## Component diagram

```mermaid
flowchart LR
    R[Reviewer client] --> H[HTTP adapter]
    H --> V[Validation and authorization]
    V --> D[Data access]
    D --> S[(SQLite)]
```

## Decision record
A modular monolith is appropriate for the assumed small workload: simpler deployment, atomic persistence and fewer network failures. SQLite serializes writes; a relational server with connection pooling is the next candidate if concurrent writes become a measured bottleneck. Do not add a cache without a measured read problem.

## Proposed production targets (not measured)
Assume 10 requests/s peak, 99.9% monthly availability and p95 latency below 250 ms. Validate with representative payloads and concurrent load; track p95, error rate, lock waits and saturation. Availability would require a deployment beyond this single local process.

## Risks and controls
| Risk | Prototype control | Production gap |
| --- | --- | --- |
| Unauthorized access | shared token, localhost | TLS, individual identity, role enforcement, token rotation |
| Injection | parameterized SQL | security review and abuse tests |
| Retry duplicates | none | scoped idempotency keys and unique constraint |
| Data loss | persistent SQLite file | tested encrypted backups, recovery objectives |
| Overload | body limit, socket timeout | bounded concurrency, rate limits, readiness checks |
| Sensitive evidence | synthetic data only | access policy, retention and redacted logs |

Deployment gate: resolve production gaps, run security and load tests, document rollback. A liveness endpoint does not establish database readiness.
