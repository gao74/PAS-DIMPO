"""Multi-criterion prioritized replay buffer: TD + reward extremity + action volatility/correction.

This module re-exports the verified implementation from pas_dimpo_full.py so the split project keeps exactly the same behavior as the submitted single-file code.
"""
from pas_dimpo.pas_dimpo_full import PrioritizedReplayBuffer
__all__=["PrioritizedReplayBuffer"]
