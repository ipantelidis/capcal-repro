"""Model loading and tokenizer utilities (Hugging Face backends).

Planned contents:

- ``backend.py``   load a causal LM with an explicit dtype/device policy, pinned revision
                   and deterministic settings; expose a minimal ``prefill`` / ``step``
                   interface over the KV cache that the decoder uses.
- ``identifiers.py`` token-id tables for document identifiers ("1".."N", "A".."Z") and the
                   structural tokens ``[``, ``]``, ``>`` for a given tokenizer, including
                   how multi-token identifiers are split.
"""
