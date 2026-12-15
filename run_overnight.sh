#!/usr/bin/env bash
# Keep the original command available from the project root.
exec bash "$(dirname -- "$0")/llm/training/run_overnight.sh" "$@"
