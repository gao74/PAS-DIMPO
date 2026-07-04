@echo off
cd /d %~dp0..
python scripts\run_from_config.py --config configs\experiments\table6_pas_dimpo_hard.json --dry-run
python scripts\run_from_config.py --config configs\experiments\table6_pas_dimpo_hard.json --override num_steps=1000 --override eval_episodes=2 --override device=cpu
