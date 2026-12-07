# API specification v1

Base URL: http://127.0.0.1:8080. Requests and responses use JSON. All findings endpoints require Authorization: Bearer <token>. The health endpoint is unauthenticated and reports liveness only.

| Method | Path | Success | Errors |
| --- | --- | --- | --- |
| GET | /health | 200 status=alive | - |
| GET | /v1/findings | 200 items array (latest 100, newest ID first) | 401, 503 |
| POST | /v1/findings | 201 finding with integer id | 400, 401, 413, 415, 503 |

Unknown authenticated GET/POST routes return 404. Each POST requires exactly four nonempty string fields (max 2000 characters each); severity is critical, high, medium or low. Maximum encoded request size is 16 KiB. Duplicate requests create separate records: do not blindly retry POST. No pagination beyond the newest 100 records in this lab.

Example (set the environment variable as described in the portfolio README):

```sh
curl -X POST http://127.0.0.1:8080/v1/findings \
  -H "Authorization: Bearer $REVIEW_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"severity":"high","artifact":"migration-plan.md","evidence":"No restore drill","recommendation":"Test restore before cutover"}'
curl -H "Authorization: Bearer $REVIEW_API_TOKEN" http://127.0.0.1:8080/v1/findings
```

Example response: {"id":1,"severity":"high","artifact":"migration-plan.md","evidence":"No restore drill","recommendation":"Test restore before cutover"}

Error response example: {"error":"invalid finding"}.
