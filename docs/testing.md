---
title: Model verification
description: Canonical test ownership, verification commands, and model-core evidence.
type: guide
status: active
language: en
owner: NHSMM
created: 2026-09-26
updated: 2026-11-25
---

# Model verification

Synthetic model-core tests are now model-owned in `tests/ml_stack/nhsmm`.
See [synthetic test ownership and transitional compatibility](synthetic-test-ownership.md).
The core tests contain no Nautilus imports or market data requirements.

Run the core tests directly from the NHSMM workspace:

```bash
python scripts/nhsmm_test_groups.py --verify
python -B -m pytest -q -p no:cacheprovider tests/ml_stack/nhsmm
```

For the full mandatory workspace gate, run each of the five
`scripts/nhsmm_test_groups.py --group GROUP` selections concurrently
and require all five groups to pass.

The independent probability-space HSMM reference moved unchanged. Assertions,
numerical tolerances, gradient/likelihood/filtering/Viterbi/finite-D+ checks, and
all surviving core behavior tests are retained. Run the full model suite for
changes to shared inference, distributions, context, configuration or artifacts.
Do not hide failures with deselections or changed tolerances; report CUDA skips.

Market-specific oracle/benchmark tooling and historical trading fixtures remain
in Nautilus (`adapter/qlib/nhsmm_research` and `tests/ml_stack/fixtures/nhsmm`).
Model-owned synthetic tests do not require these host assets. Historical
market-data comparisons remain separate host qualifications.

## Local verification and canonical test ownership

NHSMM does not maintain GitHub Actions workflows. Local checks remain:

```bash
ruff check nhsmm scripts
black --check nhsmm scripts
python scripts/smoke_cpu.py
```

The public smoke verifies finite/D+ Float32/64 causal batch/stream parity,
artifacts and fresh reset; it is not the full mathematical suite.

The canonical synthetic model-core test suite is in this repository. See
[synthetic test ownership](synthetic-test-ownership.md) for its five mandatory
parallel AWA workspace groups. The 2026-11-26 source-bound copy passed
1,582 cases with six optional/environment skips. Nautilus host integration
tests remain separate and require a pinned NHSMM revision. Record JUnit results, source identity, CUDA skips and limits.
Historical results do not qualify subsequent source revisions.

Nautilus owns its own CI configuration independently. Removing NHSMM Actions
does not remove or disable Nautilus CI.

Historical source-bound measurements and migration receipts are retained in the [verification archive](../archive/verification-history.md). They do not qualify later revisions.
