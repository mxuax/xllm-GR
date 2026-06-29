# xLLM OpenOneRec Runtime Image

- **Image**: `xllm-openonerec-runtime:latest`
- **Source container**: `gallant_elgamal` (internal dev name on benchmark host)
- **Created**: 2026-06-29T09:17:41+00:00

## Run benchmark container

```bash
docker run -d --gpus '"device=6"' --name xllm-bench \
  -v "$(pwd)":/workspace/xllm \
  -v /flashinfer_ops:/flashinfer_ops \
  -e FLASHINFER_OPS_PATH=/flashinfer_ops \
  -w /workspace/xllm \
  xllm-openonerec-runtime:latest sleep infinity
```

## Save / load tarball

```bash
docker save xllm-openonerec-runtime:latest | gzip > docker/xllm-openonerec-runtime.tar.gz
docker load < docker/xllm-openonerec-runtime.tar.gz
```

**Note**: Image tarballs are gitignored. Build or load the image locally; do not commit multi-GB layers to GitHub.
