# Results

Every number in the paper comes from a file here. All except `esp32/` are written by
`analysis/run_all.sh`.

| File | Paper | Contents |
| --- | --- | --- |
| `dataset_log.csv`, `table1_dataset.csv` | Sec. II, Table I | Record selection steps; records by source and class |
| `E1_cv_dev*.csv` | Sec. III-D | Eight classifiers under grouped cross-validation |
| `E2_*.csv` | Table IV | Methods on IEC TC 10: accuracy, confusion matrices, predictions |
| `E3_leave_one_source_out.csv` | Sec. IV-B | Leave-one-source-out per model |
| `E4_feature_ablation.csv` | Sec. III-B | Five log gases against all 19 features |
| `E5_calibration.csv`, `E5_abstention_TC10.csv` | Sec. III-E | Calibration error and coverage |
| `E6_noise_*.csv`, `E8*.csv`, `E8_choice.json` | Sec. IV-G, Fig. 4 | Simulated sensor error |
| `E7_*.csv`, `E7_choice.json` | Sec. III-D | Model selection over 80 configurations |
| `E9_protocol_effect*.csv` | Table II, Fig. 1 | Five evaluation protocols |
| `edge_model_export.json`, `edge_model_*.csv` | Sec. III-G | Exported model: size, accuracy, C-vs-Python check |
| `summary.json` | | Short summary of E1-E8 |
| `revision/R0_label_quality_by_source.csv` | Sec. II-B | Ratio-derived and laboratory labels per source |
| `revision/R1_protocol_table.csv`, `R1b_loso_per_source.csv` | Tables II, III | Majority baseline; each source held out |
| `revision/R2_size_matched.csv`, `R8_learning_curve.csv` | Fig. 2 | Size-matched control and learning curve |
| `revision/R3_TC10_*.csv` | Table IV | Wilson intervals, paired bootstrap, McNemar, per-class recall |
| `revision/R4_*.csv` | Sec. IV-E | Without ratio-derived and laboratory labels |
| `revision/R5_protocol_table_no_impute.csv` | Sec. IV-E | Without records whose missing gases were set to 0 ppm |
| `revision/R7_co_co2.csv` | Sec. IV-E | Adding CO and CO2 |
| `revision/R_summary.json` | Sec. IV-F | Includes the 69 records without a diagnosed fault |
| `revision/R9_float32_check.json` | Sec. III-G | Single-precision C against Python on 698 inputs |
| `revision/F1_seed_dependence_TC10.csv` | Table IV | 20 training seeds |
| `revision/F2_cross_source_duplicates.csv` | Sec. II-C | Near-duplicate records across sources |
| `revision/F3_class_mix_shift.csv` | Sec. IV-B | Class-mix control |
| `esp32/R10_esp32_measurements.csv` | Table V | Board measurements (entered by hand from the serial log and multimeter) |
| `figures/fig1_protocol_effect.png` ... `fig4_sensor_error.png` | Figs. 1-4 | Figures, numbered as in the paper |
