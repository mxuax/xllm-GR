#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Commit the running xLLM OpenOneRec docker container to a reusable image.
#
# Usage (on host with gallant_elgamal running):
#   bash scripts/docker/commit_runtime_image.sh
#   IMAGE_TAG=myregistry/xllm-openonerec:v1 bash scripts/docker/commit_runtime_image.sh
set -euo pipefail

CONTAINER="${XLLM_DOCKER:-gallant_elgamal}"
IMAGE_TAG="${IMAGE_TAG:-xllm-openonerec-runtime:latest}"
OUT_DIR="${OUT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/docker}"

if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
  echo "Container '${CONTAINER}' is not running." >&2
  echo "Start it first or set XLLM_DOCKER to the active container name." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

echo "[docker] Committing container '${CONTAINER}' -> '${IMAGE_TAG}'"
docker commit \
  -m "xLLM OpenOneRec benchmark runtime (flashinfer, python3.12, libxllm deps)" \
  "${CONTAINER}" "${IMAGE_TAG}"

docker image inspect "${IMAGE_TAG}" --format 'ImageID={{.Id}} Created={{.Created}} Size={{.Size}}' | tee "${OUT_DIR}/runtime_image_info.txt"

cat > "${OUT_DIR}/README.md" <<EOF
# xLLM OpenOneRec Runtime Image

- **Image**: \`${IMAGE_TAG}\`
- **Source container**: \`${CONTAINER}\`
- **Created**: $(date -Iseconds)

## Run benchmark container

\`\`\`bash
docker run -d --gpus '"device=6"' --name xllm-bench \\
  -v "\$(pwd)":/workspace/xllm \\
  -v /flashinfer_ops:/flashinfer_ops \\
  -e FLASHINFER_OPS_PATH=/flashinfer_ops \\
  -w /workspace/xllm \\
  ${IMAGE_TAG} sleep infinity
\`\`\`

## Save / load tarball

\`\`\`bash
docker save ${IMAGE_TAG} | gzip > ${OUT_DIR}/xllm-openonerec-runtime.tar.gz
docker load < ${OUT_DIR}/xllm-openonerec-runtime.tar.gz
\`\`\`

Image tarballs are gitignored; export locally as needed.
EOF

echo "[docker] Wrote ${OUT_DIR}/README.md"
echo "[docker] Done: ${IMAGE_TAG}"
