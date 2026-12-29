# OrcaFlex Validation Workspace

This folder collects OrcaFlex exports, RAO inputs, reference model files,
analysis tools, and generated comparisons. The directories containing exported
case data and comparison results have intentionally been left in place.

## Layout

| Folder | Contents |
|---|---|
| `Analysis/` | Python analysis, comparison, plotting, and test scripts. |
| `Reference_Model/` | OrcaFlex `.sim` model and `.yml` text export describing the model. |
| `Documentation/` | Written interpretation and limitations for an existing comparison. |
| `Comparison/` | Generated tables, manifests, figures, and RAFT reference outputs. This is output data, not source code. |
| `Comparison/first_order_wave_forces/` | Dir30 first-order-only comparison, matched-moored RAFT reference, and platform-only figures. |
| `Comparison/second_order_wave_forces/` | Dir30 standard-export comparison using the same updated RAFT reference; second-order drift is assumed from the export set, not verified per run. |
| `RAOS/` | OrcaFlex motion-RAO and load-RAO CSV input files. |
| `Regular_Dir0_Hs0.5395_Tp16/` | Regular-wave OrcaFlex exports, including floater, turbine, wind, and no-wind cases. |
| `Regular_Dir0_Hs2.125_Tp6.375/` | Additional regular-wave OrcaFlex case exports. |
| `JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s/` | JONSWAP case exports for direction 0 degrees, Hs 1.875 m, Tp 21.125 s. |
| `JONSWAP_gamma1_Dir0_Hs2.375m_Tp18.875s/` | JONSWAP case exports for direction 0 degrees, Hs 2.375 m, Tp 18.875 s. |
| `JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s/` | JONSWAP case exports for direction 30 degrees, Hs 2.375 m, Tp 18.875 s. |

## Analysis Scripts

Run scripts from the repository root with the selected Python environment.

| Script | Purpose |
|---|---|
| `Analysis/analyze_orcaflex.py` | Computes time-history statistics and spectra for a supplied OrcaFlex export; RAFT comparison is not yet implemented in this script. |
| `Analysis/compare_case_folders.py` | Discovers case exports, runs a zero-wind/selected-wind RAFT reference with OrcaFlex-matched mooring coefficients, and writes per-seed metrics, summaries, and a manifest. It keeps only platform-export metrics comparable to RAFT platform DOFs. Supports `--case`, `--case-root`, `--wind-speed`, `--raft-frequency-step`, `--raft-max-frequency`, and `--output`. |
| `Analysis/compare_response_levels.py` | Uses a batch-comparison manifest to compare the VolTurnUS platform channels with RAFT platform DOFs. Displacement uses `Primary WF`; velocity and acceleration use global translations/body angular channels. |
| `Analysis/compare_regular_wave.py` | Fits OrcaFlex regular-wave harmonics and compares them with RAFT; includes a `--self-test` option. |
| `Analysis/compare_wind_vs_nowind.py` | Compares the regular-wave wind and no-wind exports against their RAFT references. |
| `Analysis/compare_raos.py` | Compares motion RAOs with saved RAFT RAOs and inventories OrcaFlex load-RAO inputs. It does not claim a force comparison without matching force definitions and reference frames. |
| `Analysis/plot_case_results.py` | Produces summary figures from batch-comparison CSV outputs. |
| `Analysis/plot_wave_spectrum_comparison.py` | Compares OrcaFlex `Sea surface Z` FFT amplitudes with the RAFT wave spectrum. |
| `Analysis/test_compare_case_folders.py` | Unit tests for case discovery, metric calculation, and plotting helpers. |
| `Analysis/test_compare_raos.py` | Unit tests for RAO comparison plotting. |
| `Analysis/test_compare_response_levels.py` | Unit tests for band-limited response metrics. |

The comparison scripts use exports under this workspace and write generated
outputs under `Comparison/`. RAFT calculations also require the repository's
`examples/special_course_singlef.py` and the design YAML files under `designs/`.
Check each output `run_manifest.json` for the exact inputs, settings, and
limitations used for that run.

## Run Tests

From the repository root:

```powershell
python -m unittest discover -s OrcaFlex_Validation/Analysis -p "test_*.py"
```

For project-root defaults, run a script from the repository root. Supply
`--help` to inspect its supported arguments before running it. For example:

```powershell
python OrcaFlex_Validation/Analysis/compare_case_folders.py --help
python OrcaFlex_Validation/Analysis/compare_raos.py --help
```

## Interpretation Notes

- Folder and file names are labels, not proof of run settings. Use the source
  OrcaFlex model/run setup and the generated manifest to verify conditions.
- Keep `Dynamic` and `Primary WF` channels separate and confirm frames,
  reference points, axes, and filtering before interpreting differences.
- A motion-RAO comparison is not a wave-force comparison. OrcaFlex load RAOs
  need matching RAFT force outputs, units, phase conventions, reference point,
  and coordinate frame before a quantitative force comparison is valid.
- RAFT frequency limits, turbine status, environmental loads, and random-seed
  treatment are documented limitations in the generated comparison reports.