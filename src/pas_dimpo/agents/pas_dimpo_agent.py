"""PAS/AM-DIMPO agent and AgentConfig.

This module re-exports the verified implementation from pas_dimpo_full.py so the split project keeps exactly the same behavior as the submitted single-file code.
"""
from pas_dimpo.pas_dimpo_full import AgentConfig, PASDIMPOAgent, build_agent_config
__all__=["AgentConfig","PASDIMPOAgent","build_agent_config"]
