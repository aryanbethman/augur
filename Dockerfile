# augur with vLLM, no GPU needed:
#   docker build -t augur .                        (--build-arg VLLM=0.36.0 for the newest supported vLLM)
#   docker run --rm -v "$PWD:/work" -v augur-hf:/root/.cache/huggingface augur --model Qwen/Qwen3-1.7B \
#       --hardware RTX4060Ti --workload trace.jsonl --output out.csv
# The volume keeps the tokenizers `augur bench` downloads. About 10 GB: vLLM's wheel brings PyTorch and its CUDA libraries.
FROM python:3.12-slim
ARG VLLM=0.33.0
ARG EXTRAS=lmcache
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /opt/augur
# vLLM first: this layer stays cached when only augur changes
RUN uv pip install --system --no-cache "vllm==${VLLM}"
COPY pyproject.toml README.md ./
COPY augur ./augur
RUN uv pip install --system --no-cache ".[${EXTRAS}]"
WORKDIR /work
ENTRYPOINT ["augur"]
