"""Training entry points.

This module re-exports the verified implementation from pas_dimpo_full.py so the split project keeps exactly the same behavior as the submitted single-file code.
"""
from pas_dimpo.pas_dimpo_full import train_diffusion_algo, run_ppo_train, create_run_dirs
__all__=["train_diffusion_algo","run_ppo_train","create_run_dirs"]
