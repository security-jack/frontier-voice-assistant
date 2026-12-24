# Local MCP Sidecar Bridge

`stdio_http_bridge.py` wraps an existing stdio MCP server container behind a private HTTP JSON-RPC 2.0
endpoint (`POST /mcp`, `GET /healthz`, port `8090`) with zero external Python dependencies.

- Runs read-only (`read_only: true`), drops privileges to UID/GID `10001` after copying `/run/secrets/*`
  into `/tmp/mcp-secrets` (`0400`), and binds strictly inside a private Docker bridge shared only with
  `ha-voice-hub` (publish **no** host ports).
- Mount `/tmp` as a fresh tmpfs on each container start. The bridge rejects pre-existing runtime
  directories that are symlinks or are not root-owned.
- Configure allowed endpoints in the gitignored `data/mcp_servers.json` (see `mcp_servers.example.json`).
  Set `read_tools` to the exact read operations to expose. Without an explicit list, known mutating
  names are still blocked from read-only lookups. Host health servers require admin access.
- Verify all configured sidecars from inside the hub container:
  ```bash
  docker compose exec -T ha-voice-hub ha-voice --test-mcp
  ```
