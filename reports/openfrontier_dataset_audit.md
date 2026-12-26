# OpenFrontier-10K Dataset Audit Report

- **Dataset**: `aimar00/OpenFrontier-10K` (MIT License)
- **Audited At**: `2026-12-25T15:55:24.443872+00:00`
- **Total Raw Records**: `10051`
- **Valid Clean Records**: `8624`
- **Removed/Flagged Records**: `1427` (logged to `datasets/manifests/openfrontier_removed.jsonl`)

## Quality & Integrity Checks
- Empty prompts: `0`
- Empty solutions: `0`
- Truncated/short solutions (<15 chars): `53`
- Malformed `messages`: `0`
- Exact duplicate prompts: `0`
- Near-duplicate prompts: `1374`

## Length & Token Distribution
- Average prompt length: `3709.5` chars
- Average solution length: `6526.39` chars
- `output_tokens` min / median / mean / max: `27` / `3105` / `7311.05` / `72433`

## Verified Distribution (Metadata Only)
- `True`: `10051`

## Domain Distribution
- `ai_research`: `2803`
- `terminal_code`: `2227`
- `ml_math`: `1763`
- `kernel`: `1440`
- `cyber`: `532`
- `low_refusal_aligned`: `314`
- `ai_ml_research`: `250`
- `long_context`: `228`
- `omniscience_cal`: `210`
- `engineering_swe`: `191`
- `calibration_style`: `93`

## Difficulty Distribution
- `hard`: `5702`
- `stretch`: `4034`
- `med_hard`: `315`

## Top Sources
- `hkust-nlp/drkernel-rl-data`: `1210`
- `m-a-p/SuperGPQA`: `979`
- `bigcode/bigcodebench`: `728`
- `PrimeIntellect/INTELLECT-3-RL:math`: `675`
- `PrimeIntellect/SWE-rebench-V2-Filtered-Verified`: `669`
- `jm-rt/arvo-cybergym-2000`: `503`
- `openbmb/UltraData-RL-2609:Math`: `478`
- `PrimeIntellect/Terminal-Lego-15k`: `338`
- `bench-llm/or-bench:80k`: `314`
- `princeton-nlp/SWE-bench_Verified`: `296`
- `PrimeIntellect/Multi-SWE-RL-Verified`: `288`
- `PrimeIntellect/INTELLECT-3-RL:science`: `262`
- `zwhe99/DeepMath-103K`: `239`
- `m-a-p/SuperGPQA:hard`: `232`
- `GPUMODE/kernelbot-data:helion_b200_nebius`: `230`
