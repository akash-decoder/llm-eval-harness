# Migration plan and operational runbook

Scenario: add display_name without changing the original customer name. Lab uses an in-memory SQLite database. A production deployment would require engine-specific migration design, real backups, and staging validation.

## Proposed production sequence
1. Assign incident commander, migration operator and independent reviewer. Confirm approved change window and communication channel.
2. Verify tested backup/restore, replica health, disk capacity and baseline request error rates. Record row count and representative checksums. If restore cannot be demonstrated, stop.
3. Deploy backward-compatible code that still reads name. Add a nullable column with engine-appropriate lock timeout. Backfill in bounded batches with checkpoints; monitor locks and replication lag.
4. Dual-write both fields transactionally during the compatibility window; verify full null/mismatch counts and sample records. Read the new field behind a feature flag.
5. Canary at 5%, then 25%, then 100% only after a proposed 15-minute observation window per stage. Keep old column through rollback window. Remove it only in a separate approved change.

## Example go/no-go gates (targets, not observed metrics)
| Check | Go | Stop / rollback |
| --- | --- | --- |
| Data mismatch | 0 unexpected rows | any mismatch |
| Error rate | below 1% and within baseline tolerance | above threshold for 5 min |
| p95 latency | below 250 ms | above threshold for 5 min |
| Replica lag (if replicated) | below 5 seconds | above threshold for 2 min |

## Incident response
On stop: freeze rollout, disable new read path, preserve logs and migration checkpoint, notify incident commander. Keep backward-compatible schema unless verified safe to remove. Never restore over live writes without a reconciliation plan. If irreversible writes occurred, use forward repair or point-in-time recovery plus replay with explicit approval. Recheck data integrity, health and customer-facing metrics before reopening traffic.

## Lab verification
The runnable demo tests a forced failure before commit, a successful upgrade and a safe downgrade. The downgrade refuses to discard divergent new values. It does not measure uptime, concurrency, recovery time or production load.
