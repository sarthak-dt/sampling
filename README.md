# SamplingValidationUtility

Independent Streamlit utility for validating the production CAN signal sampler.

The files under `sampling/` are byte-for-byte copies from StellarAI commit
`e687d1658b692514aa7aef8b258f1dedd9159850`. Their SHA256 values are recorded
in `SOURCE_MANIFEST.txt`. The sampling implementation uses NumPy and lazily
imports `asammdf.MDF` and `asammdf.Signal`. `ca_conversion_sampling.py` only
uses Python's standard library (`decimal`). DBC extraction is performed using
the same `MDF.extract_bus_logging(database_files={"CAN": ...})` API used in
StellarAI. No StellarAI application, database, Redis, or Celery imports are
needed.

Install runtime dependencies, then start the app:

```sh
python -m pip install -r requirements.txt
streamlit run app.py
```

For the test suite, install `requirements-test.txt` first.

The Streamlit app accepts one or more MF4, BLF, or ASC CAN logs and matching
DBC files, then displays
unsampled decode, 1-second sampling, and 0.5-second sampling results. It offers
per-method selected-signal CSV and complete MF4 downloads, optional long-form
all-signals CSV exports, a combined selected-signal CSV, and
HTML, Word, and PDF reports. Each method has an interactive Plotly graph with
timestamp/value details on hover.
MF4 logs use asammdf's bus logging decode. BLF and ASC logs use python-can to
read frames and cantools to decode them with the selected DBC before creating
the MDF passed to the unchanged sampler. Files are paired by matching filename
stem when possible; otherwise select a DBC for each log. A single uploaded DBC
is applied to each uploaded log.
Processing uses the copied original sampling implementation without changing
its algorithm. Byte-valued channels are decoded for graph display so they can
be serialized by Plotly; output MF4 and CSV values are not modified.

The modules in `sampling_validation/` separate MF4 processing, statistics,
graphs, CSV exports, and reports from the Streamlit UI. Large channel arrays
are read on demand from per-run MF4 files; only small run metadata and artifact
paths are kept in Streamlit session state.

The app uses Stellar's existing blue-and-white brand mark and favicon from
`branding/`.

The command-line driver is also available:

```sh
python main.py path/to/can_messages.mf4 path/to/matching.dbc
```

The command-line driver decodes the same source twice independently and writes
`output/sampled_1s.mf4` and `output/sampled_0_5s.mf4`. Test files supplied to
the utility belong in `samples/`; no proprietary customer inputs are included.

`tests/` contains copied production sampling unit tests. Run with
`python -m unittest discover -s tests -v`.

The test suite also uses the matched J1939 pair in `samples/` and exercises
real DBC decoding, all three processing paths, statistics, bin timestamps,
sample preservation, chart creation, CSV/MDF generation, report creation, and
the Streamlit upload-to-download screen.

The combined CSV uses exact timestamp matching. Duplicate timestamps are paired
by occurrence order; unmatched timestamps remain blank, and invalid timestamps
are left unmatched. It does not round timestamps, interpolate, or invent data.
Statistics are computed from the selected method's physical engineering values;
standard deviation uses the sample formula (`ddof=1`). Numeric graph traces may
be decimated for display while retaining each plotted bucket's minimum and
maximum at their original timestamps; CSV/MF4 exports and statistics use the
complete output signal.

Uploaded input files and generated MF4/CSV/report artifacts are held in a
per-session temporary directory under the system temporary folder. The session
stores only the run manifest and artifact paths, not full channel arrays.

No comparison against the full StellarAI execution has been performed. Review
`VALIDATION_SUMMARY.md` for the runs completed and any data-dependent items.
