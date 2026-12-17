# Locked Strict-FP32 Checkpoints

Because each 5-seed Top-3 averaged checkpoint exceeds GitHub's 100 MB per-file repository limit (10 files, ~3.17 GB total), the locked checkpoints are distributed as assets under [GitHub Releases](https://github.com/nzxzzxq/HADR-AMP/releases) (and will be archived on Zenodo upon acceptance).

Download the `.pt` files from Releases and place them directly in this `checkpoints/` directory:

- `hadr_amp_multiamp_seed1024.pt` (362.1 MB)
- `hadr_amp_multiamp_seed2024.pt` (362.1 MB)
- `hadr_amp_multiamp_seed2025.pt` (362.1 MB)
- `hadr_amp_multiamp_seed2026.pt` (362.1 MB)
- `hadr_amp_multiamp_seed42.pt` (362.1 MB)
- `hadr_amp_transimbamp_seed1024.pt` (272.1 MB)
- `hadr_amp_transimbamp_seed2024.pt` (272.1 MB)
- `hadr_amp_transimbamp_seed2025.pt` (272.1 MB)
- `hadr_amp_transimbamp_seed2026.pt` (272.1 MB)
- `hadr_amp_transimbamp_seed42.pt` (272.1 MB)

After placing the files here, verify exact IEEE-754 FP32 replay (`0.00e+00` GPU max diff):

```bash
python scripts/verify_checkpoint_replay.py
```
