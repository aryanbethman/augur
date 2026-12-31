"""The simulator: real vLLM engines on one virtual clock, with no GPU."""

from augur import vllm_platform

vllm_platform.ensure()
