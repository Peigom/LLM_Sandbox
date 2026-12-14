#!/usr/bin/env bash
# Use the local image's installed CPU PyTorch without starting its web service.
set -eu
cd "$(dirname "$0")"
exec docker run --rm --pull=never --network none --read-only \
    --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges \
    --tmpfs /tmp:rw,size=256m --volume "$PWD:/work:ro" --workdir /work \
    --env HOME=/tmp --env OMP_NUM_THREADS=2 --entrypoint python \
    ghcr.io/open-webui/open-webui:main -B "$@"
