# Phase 2 validation summary

This records the state at the end of Phase 2. Phase 3 later added a real J1939
MF4/DBC sample and ran full pipeline validation; see `PHASE3_TEST_REPORT.md`.

## Completed

- Verified the copied sampler files against commit `e687d1658b692514aa7aef8b258f1dedd9159850`; SHA256 values are in `SOURCE_MANIFEST.txt`.
- Ran the existing production sampling test suite from this independent project: **17 tests passed** in **0.302 s**. It covers 1-second and 0.5-second bin behavior, preservation of min/median-nearest/max values, unsorted timestamps, gaps, marker persistence, and MF4 save/reopen round trips.
- `numpy 2.2.6`, `asammdf 8.8.27`, and `cantools 45.0.0` are installed in the current environment. The two copied modules require NumPy and asammdf at runtime; `cantools` is used by asammdf's DBC decoding dependency. The declared runtime requirements are minimal: NumPy and asammdf.
- Production decoding API confirmed from StellarAI's `ca_conversion_manger.py`: `MDF.extract_bus_logging(database_files={"CAN": ...}, version=...)`, with `ignore_value2text_conversion=True` and `ignore_invalid_signals=True` when supported by the installed asammdf signature.

## Not run / remaining issues

- No MF4 or DBC inputs were present in the available project tree. Therefore the driver has **not** been run against an actual matched CAN MF4/DBC pair, the requested standalone 1-second and 0.5-second output files have not been generated, and full StellarAI-vs-standalone equivalence has not been tested.
- The production test suite validates sampler outputs and MF4 round trips using synthetic in-memory signals. It does not validate CAN DBC decoding from a raw bus-log MF4.
- The driver records elapsed time, peak RSS, and before/after channel counts when run. Per-channel fallback and append errors are swallowed inside the original sampler by design, so detailed skipped-channel/error counts are not currently observable without changing original behavior.
- `resource.ru_maxrss` units vary by platform (KiB on Linux, bytes on macOS); interpret the reported field accordingly.

No sampling algorithm changes or fallback samplers were introduced.
