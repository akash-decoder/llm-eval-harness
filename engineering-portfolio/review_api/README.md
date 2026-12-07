# Review findings API

A local REST API for recording actionable engineering review findings. See [design](design.md) and [contract](api.md). The source uses parameterized SQL, bounded request bodies, a shared token, explicit validation, and one database connection per request. No client data is included.

Run from the portfolio root as described in its README.
