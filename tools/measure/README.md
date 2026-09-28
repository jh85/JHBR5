# Measurement tools (September 2026)

Written during the 2026-09 rental; see `docs/RETROSPECTIVE_2026-09.md` for what
each one is for and what it showed. Paths inside the scripts are absolute
(`/workspace/...`) as used on that machine — adjust for a new host.

| script | what it measures |
|---|---|
| `m2_eval.py` | **M2**: value-net error vs held-out deep Suisho11 scores. The metric that ranks value nets when the validation loss cannot. |
| `value_quant_gap.py` | float-vs-integer WDL gap for v1/v3 value nets (`runs/v2x/quant_gap.py` handles policy nets). |
| `nps_probe.py` | in-engine NPS at fixed nodes with per-option overrides. **Use this, not `bench_nnue`**, for any speed decision. |
| `pol_quality.py` | policy top-1/top-3 agreement and CE vs the teacher's own distributions, plus the target entropy floor. |
| `gate.sh` | one-line SPRT gate vs the incumbent pair: nodes or `t<ms>` byoyomi, `MAX_PAIRS`, `GATE_WORKERS`, `SEED`. |

Pooling independent gates: sum `pentanomial_a_points_0_to_2` over a gate's
`round_*/summary.json` files and feed `tools/sprt.py --pentanomial ... --for-b`.
Use a fresh `SEED` for batches that are meant to be pooled.
