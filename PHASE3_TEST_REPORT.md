# Phase 3 implementation and test report

Date: 2026-12-07

## Implemented

- Streamlit UI in `app.py`, with MF4/DBC upload, names and file sizes, progress, three vertically stacked methods, shared signal selection, graphs, statistics, CSV/MF4 downloads, combined CSV, and HTML/Word/PDF reports.
- Separate modules in `sampling_validation/`: `processing.py`, `statistics.py`, `graphs.py`, `exports.py`, `reports.py`, and method constants.
- No-sampling output is the DBC-decoded asammdf output. The 1-second and 0.5-second outputs both call the unchanged `resample_mdf()` from the copied production source. No sampling calculation was added to the UI or statistics modules.
- Channel arrays are read from output MF4 files when needed and are not kept in Streamlit session state. Run artifacts live under the system temporary directory for the Streamlit session. Uploaded MF4 limit is set to 2 GiB in `.streamlit/config.toml`.
- Input and per-method output MF4/DBC sizes are shown in human-readable B, KB, MB, or GB units; the no-sampling section labels its output size as the decoded MF4 size.
- Each method has its own interactive Plotly chart with timestamp/value hover. Sparse traces show point markers so values separated by NaN empty-bin gaps remain visible. Byte-valued channels are decoded for display before Plotly JSON serialization; stored MF4/CSV values remain unchanged. Large numeric traces may be decimated for display while retaining per-bucket extrema at source timestamps. The UI explains how the three methods differ below their graphs.
- Statistics use each method's physical engineering values. The UI and report state the data source. Standard deviation uses the sample formula (`ddof=1`); non-finite values are excluded from numeric statistics and counted separately.
- Numeric graph rendering decimates only the displayed trace when it exceeds 30,000 points, keeping each visual bucket's minimum and maximum at their original timestamps. Statistics and exports use full output data.

## Real input used

- `samples/J1939_demo_input.MF4` (5.1 MiB), with `samples/J1939_Demo_v1_0.dbc` (1.9 KiB).
- The DBC defines `EngineSpeed` and `WheelBasedVehicleSpeed`.
- The `EngineSpeed` values were independently checked against direct `cantools` decoding of matching raw CAN frames; the first 100 matching values agreed.
- Sample SHA256: MF4 `330d740eb54ff855a6d327bd519ce4a906d782290a9514ce3559c0e144044133`; DBC `7d8642fc186d725a221ae7958c4fe21c5d6fc192d551081d3cec6f8768d03043`.

## Results

| Method | Output channels | EngineSpeed points | MF4 output size | Min rpm | Max rpm | Mean rpm | Median rpm | Std dev rpm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No sampling | 2 | 19,584 | 93,104 bytes | 913.25 | 1,761.75 | 1,302.811964 | 1,273.6875 | 133.240784 |
| 1-second sampling | 2 | 588 | 11,112 bytes | 913.25 | 1,761.75 | 1,302.883929 | 1,273.75 | 135.112961 |
| 0.5-second sampling | 2 | 1,176 | 16,880 bytes | 913.25 | 1,761.75 | 1,302.776573 | 1,274.0 | 133.752132 |

All sampled `EngineSpeed` observations matched original decoded timestamp/value pairs and were assigned to bins for their configured interval, with at most three observations per populated bin. The unsampled timestamp span was `1210048.81675`–`1210244.6598` seconds; sampled timestamps remained observed times, ending at `1210244.4702` seconds for both intervals. The sampler does not construct a regular interpolated grid for non-empty bins. Min and max values matched the unsampled output for both intervals.

One measured processing run took **0.112 s** total: decode and unsampled save **0.032 s**, 1-second sampler and save **0.010 s**, and 0.5-second sampler and save **0.017 s**. Peak process RSS was **159,696 KiB** (about **156.0 MiB**) on this environment. These timings describe this 5.1 MiB demo input and are not a large-file performance guarantee.

## Combined CSV alignment

The combined CSV uses an outer join on exact timestamp values. Repeated timestamps are paired by occurrence order within each source signal. Unmatched samples remain blank in other method columns. Non-finite timestamps are kept as separate unmatchable rows. Timestamps are not rounded, and the application does not interpolate or invent values. Unit tests verify unmatched, repeated, and invalid timestamps.

## Verification

- `python3 -m unittest discover -s tests -v`: **34 tests passed** (existing sampler tests, alignment/statistics/file-size/interactive-graph unit tests, real MF4/DBC integration tests, and a Streamlit `AppTest` upload-to-download smoke test).
- Real integration tests reopened each MF4 output, checked sample/bin timestamps and value preservation, independently checked DBC decode values, calculated method-specific statistics, verified CSV row counts and exact timestamp alignment, rendered chart PNGs, and generated HTML, DOCX, and PDF reports.
- Streamlit AppTest uploaded the real sample pair, ran the UI workflow, confirmed three interactive charts and nine expected download controls, and found no page exceptions, errors, or warnings.
- The copied sampler source checksums continue to match `SOURCE_MANIFEST.txt`.

## Limits

- Tests use the included demo input, not a customer measurement or a very large MF4.
- Equivalence against running the full StellarAI application was not tested.
- The original sampler intentionally handles some per-channel failures internally; the utility reports channels missing between decoded and sampled outputs, but cannot expose swallowed internal exception details without changing that original implementation.
- This is not Dockerized. The app can be started with `streamlit run app.py` after installing `requirements.txt`.
