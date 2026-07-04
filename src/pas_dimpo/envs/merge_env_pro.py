"""Paper-aligned ramp merging environment: state, reward, density, geometry, safety filter.

This module re-exports the verified implementation from pas_dimpo_full.py so the split project keeps exactly the same behavior as the submitted single-file code.
"""
from pas_dimpo.pas_dimpo_full import MergeEnvPro, SafePenaltyWrapper, FixedInitialActionWrapper, make_env_for_sb3
__all__=["MergeEnvPro","SafePenaltyWrapper","FixedInitialActionWrapper","make_env_for_sb3"]
