#!/usr/bin/env bash
set -euo pipefail

export PATH="${HOME}/.local/bin:${HOME}/.local/node/bin:${PATH}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_DIR="${REPO_ROOT}/tools/roboview"

if [ ! -d "${APP_DIR}/node_modules/electron" ]; then
  (cd "${APP_DIR}" && npm install)
fi
if [ ! -x "${APP_DIR}/node_modules/electron/dist/electron" ]; then
  (cd "${APP_DIR}" && node node_modules/electron/install.js)
fi

unset ELECTRON_RUN_AS_NODE
cd "${APP_DIR}"
exec ./node_modules/.bin/electron . "$@"
