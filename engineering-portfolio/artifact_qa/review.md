# Engineering artifact review memo

Decision: request changes on the flawed capacity model. This is a synthetic review exercise, not a client deliverable. Source: flawed.csv, row 2. Corrected calculations are in capacity.csv.

| ID | Severity | Evidence | Impact | Required correction |
| --- | --- | --- | --- | --- |
| F-01 | Critical | 3 workers x 80 rps = 240 rps, below 300 rps | queue growth and failed requests under assumed peak | at least 4 workers for theoretical throughput; benchmark and add headroom |
| F-02 | High | 180,000 reported requests vs 300 x 3,600 = 1,080,000 | sixfold underestimate of volume | recompute from rps and seconds |
| F-03 | High | 180,000 reported bytes vs 1,080,000 x 1,024 = 1,105,920,000 bytes | storage underestimation | use bytes per request, correct volume, and explicit units |

## Presentation review exercise
Flawed claim: “Three workers guarantee peak performance; required storage is 180 KB.” Reject: theoretical worker capacity falls short and storage math uses inconsistent units. A guarantee also requires empirical evidence.

Corrected 4-slide engineering presentation outline:
1. Goal and assumptions: 300 rps peak, one hour, 1,024 bytes per request, assumed 80 rps per worker.
2. Volume and storage: 1.08 million requests, about 1.106 GB raw payload (decimal units); exclude indexes, replicas and retention.
3. Capacity: minimum four workers under ideal linear scaling; 93.75% theoretical utilization at peak. For 70% target utilization, ceil(300/(80 x 0.7)) = 6 workers, subject to testing.
4. Decision: approve load-test plan, not production capacity. Validate sustained and burst load, p95 latency, failure tolerance and cost before approving deployment.

## Review rubric
Critical = likely outage/data loss/security exposure under assumptions; high = material correctness or decision error; medium = missing detail that affects execution; low = editorial issue. Each finding needs a source location, evidence, impact, recommendation and verification method. Close the three findings only when calculations are reproducible and a reviewer confirms corrected presentation claims. Production readiness requires more than arithmetic.
