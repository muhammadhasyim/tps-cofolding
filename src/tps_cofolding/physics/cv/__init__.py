"""GPU collective variables that need per-atom chemistry, not just indices.

Each module here builds its lookup tables once, at CV construction, and keeps
only device tensors for the call path, so evaluating a CV on a walker batch
never leaves the GPU. None of them import ``boltz``: they run in the of3p
environment too.
"""
