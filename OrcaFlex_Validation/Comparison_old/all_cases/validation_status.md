# Preliminary Results: Recalculation Required

The initial batch finished six conditions and wrote 414 per-seed metric rows.
These files were generated before the RAFT frequency-grid correction.

- The initial RAFT grid ended at 0.15 Hz. The Tp=6.375 s case has a peak at approximately 0.15686 Hz, outside that grid. Its selected response and integrated spectral comparisons must not be used as validated results.
- All initial irregular-wave spectra share the 0.15 Hz cutoff. Their integrated variances omit higher-frequency response; equality of the requested and reconstructed Hs does not prove adequate frequency coverage.
- The updated batch driver extends the cutoff to at least three times the peak frequency. Frequency-cutoff convergence still needs to be assessed; these corrected references have not yet been calculated.
- RAFT uses the parked turbine and an assumed nominal wind input of 17.1 m/s unless the filename says no wind. This does not establish matching OrcaFlex controller, turbine state, wind loads, or run-specific settings.
- The same platform reference is currently used for both export families. Their axes and reference points are unverified; turbine-point translational responses are not a validated hub comparison.
- The Regular_Dir0_Hs2.125_Tp6.375 folder is treated as PM based on its filenames, with the conflicting Regular folder label recorded in the manifest.

The seed parsing and metric calculations passed five focused tests. The complete batch parsed all source exports successfully, but those checks do not establish physical equivalence between the two models.