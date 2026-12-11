#!/usr/bin/env bash
# The Viam module's entrypoint (meta.json): viam-server runs this with the module socket as its argument.
set -euo pipefail
cd "$(dirname "$0")"
[ -n "${MUJOCO_GL:-}" ] || { [ "$(uname -s)" = Darwin ] && export MUJOCO_GL=cgl || export MUJOCO_GL=egl; }
exec uv run --quiet python -m portrait_sim.module "$@"
