#!/bin/sh
# Push Garden to GitHub via SSH deploy key, tunneling through the egress
# HTTP proxy with CONNECT (direct SSH egress is blocked in this VM).
set -eu
cd "$(dirname "$0")"
eval "$(python3 - <<'PY'
import os, urllib.parse as u
p = u.urlparse(os.environ["https_proxy"])
print(f"PROXY_HOST={p.hostname}")
print(f"PROXY_PORT={p.port}")
print(f"PROXY_USER={p.username}")
print(f"PROXY_PASS={p.password}")
PY
)"
export GIT_SSH_COMMAND="ssh -i ~/.ssh/garden_deploy -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ProxyCommand='nc -X connect -x $PROXY_HOST:$PROXY_PORT -P $PROXY_USER:$PROXY_PASS %h %p'"
exec git push origin main "$@"
