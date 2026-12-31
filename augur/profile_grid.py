"""Run the LLMServingSim fork's profiler with a finer measurement grid, without changing the fork's files.

    cd FORK && python -m augur.profile_grid profile MODEL ...      (the arguments of `python -m profiler`)

``augur.profile`` runs its layers stage through this (``--grid coarse`` runs the fork's own grid). The fork doubles
from point to point, which is too far apart in two places (RTX 4060 Ti, Qwen3-1.7B, Dec 27 2026):

* layer tables: 1024 then 2048 tokens. A step of 2,048 tokens fills the budget, and every step size between is a
  straight line. Here: every 8 tokens, and one token above each multiple of 64, where the time jumps.
* attention of decodes beside a prefill: it bends where the decodes' cached tokens add up to some 70k, and the counts
  measured there were 45, 64, 91 and 128. Here: also every 8 decodes from 40 up, the maximum less one (a full batch
  with one prefill), and KV lengths half way between the doublings.
* attention of decodes alone: the counts were 4, 6, 8, 11 and 16, and a step jumps from 4 decodes to 5. Here: every count
  to 16, every 4 to 64, every 8 above, and KV lengths half way between the doublings up to the longest.

The attention sweep gets about twice as long.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import runpy
import sys

MODULE = "profiler.core.categories"
EDITS = (
    # layer tables
    ("        for n in union_grid(limits.max_num_batched_tokens, args.grid_factor, plan.forward_sizes):\n",
     "        top = limits.max_num_batched_tokens\n"
     "        for n in sorted({*union_grid(top, args.grid_factor, plan.forward_sizes), *range(8, top + 1, 8),\n"
     "                         *range(65, top + 1, 64)}):\n"),
    # decode counts of steps without a prefill
    ("        pure_decode_vals = sorted(base_decode | {n for values in decode_anchors.values() for n in values})\n",
     "        most = limits.max_num_seqs + 1\n"
     "        pure_decode_vals = sorted(base_decode | {n for values in decode_anchors.values() for n in values}\n"
     "                                  | {n for n in (*range(1, 17), *range(20, 64, 4), *range(64, most, 8)) if n < most})\n"),
    # decode counts and KV lengths beside a prefill
    ("        base_chunks, base_decode = set(chunk_vals), set(n_dec_vals)\n",
     "        base_chunks, base_decode = set(chunk_vals), set(n_dec_vals)\n"
     "        mixed_decode_vals = sorted(base_decode | set(range(40, limits.max_num_seqs, 8)) | {limits.max_num_seqs - 1})\n"),
    ("        # The prefill key axis needs more reach",
     "        halves = {v * 3 // 2 for v in kv_vals if 256 <= v and v * 3 // 2 <= kv_cap}\n"
     "        fine_kv = {v for v in halves if v <= 3072}\n"
     "        # The prefill key axis needs more reach"),
    ("else n_dec_vals if chunk in base_chunks else [0]", "else mixed_decode_vals if chunk in base_chunks else [0]"),
    ("                    for kv_d in kv_vals:\n",
     "                    for kv_d in sorted({*kv_vals, *(fine_kv if chunk else halves)} if n_dec else kv_vals):\n"),
)


def finer(source: str) -> str:
    """The fork's categories.py with the finer grid. Raises ValueError if the fork no longer reads as expected.
    Called by: _Loader."""
    for old, new in EDITS:
        if source.count(old) != 1:
            raise ValueError(f"{MODULE} of this fork has changed ({old.strip()!r} found {source.count(old)} times): "
                             "augur.profile --grid coarse uses the fork's own grid")
        source = source.replace(old, new)
    return source


class _Loader(importlib.machinery.SourceFileLoader):
    """Compiles MODULE from its edited source, past any cached bytecode."""

    def get_code(self, fullname):
        path = self.get_filename(fullname)
        return compile(finer(self.get_data(path).decode()), path, "exec")


class _Finder:
    """Hands MODULE to _Loader; every other import goes its usual way. Called by: main."""

    @staticmethod
    def find_spec(name, path=None, target=None):
        if name != MODULE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        return spec and importlib.util.spec_from_file_location(name, spec.origin, loader=_Loader(name, spec.origin))


def main() -> None:
    sys.meta_path.insert(0, _Finder)
    runpy.run_module("profiler", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
