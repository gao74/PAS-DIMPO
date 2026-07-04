"""Shared utilities.

This module re-exports the verified implementation from pas_dimpo_full.py so the split project keeps exactly the same behavior as the submitted single-file code.
"""
from pas_dimpo.pas_dimpo_full import set_seed, ensure_dir, current_time_str, flatten_obs, soft_update, compute_ttc, linear_schedule
__all__=["set_seed","ensure_dir","current_time_str","flatten_obs","soft_update","compute_ttc","linear_schedule"]
