"""Virtual-clock prices of vLLM's structured-output work (xgrammar backend), measured on the machine augur runs on.

The compile and bitmask work is CPU time on the engine's host. augur runs the real xgrammar code, but what it costs
on the virtual clock comes from these figures, never from the host's own timing (which would make a run depend on the
machine's load): a request waits ``GRAMMAR_COMPILE_MS`` (``GRAMMAR_HIT_MS`` for a grammar the compiler has cached)
before vLLM's scheduler may run it, and each step takes ``GRAMMAR_STEP_US`` more per request that samples under a
grammar. Measured with ``scripts/grammar_costs.py`` on the 12th Gen i7-12700 host (one core, xgrammar, Qwen3's 151,936
token vocabulary), over 156 requests with 26 distinct grammars (JSON schemas of 150 to 2,100 characters, regexes,
choices; tokens from a real run): a first compile averaged 4.8 ms (median 2.3; 0.8 to 30 ms, a 2,100-character schema
30 ms), one found in the cache 0.09 ms, the backend's start-up (tokenizer tables, at the first grammar) 580 ms, and
a step 23 us per structured request (bitmask fill 17.4 us, FSM advance 3.6 us per token). The real server's pool
threads compiled the same run's grammars in 0.06 ms median, 0.65 mean, 22.6 max.
"""

GRAMMAR_COMPILE_MS = 4.8
GRAMMAR_HIT_MS = 0.09
GRAMMAR_INIT_MS = 580.0
GRAMMAR_STEP_US = 23.0


class StructuredOutputsError(ValueError):
    """A structured-output request augur cannot serve as vLLM would."""
