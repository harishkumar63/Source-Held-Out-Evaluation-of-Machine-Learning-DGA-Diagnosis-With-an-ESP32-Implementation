# Data

Put `dga_provenance.csv` in this folder. It comes from the PICL compilation:

https://github.com/yhtang714/PICL-for-Risk-Aware-Transformer-Fault-Diagnosis-from-Dissolved-Gas-Analysis
(file `data/dga_provenance.csv`, commit ec96242, 1,622 rows)

The file combines:

- the IEC TC 10 database of inspected faults (M. Duval and A. dePabla, IEEE Electr.
  Insul. Mag., 2001, doi:10.1109/57.917529), used here as the external test set;
- an IEEE DataPort dataset (E. Li, 2019, doi:10.21227/h8g0-8z59);
- the NCEPR, NE Grid and Fujian utility case books, which have no separate publication;
- cases published by M. Duval (IEEE Electr. Insul. Mag., 2002,
  doi:10.1109/MEI.2002.1014963) and by A. Abu-Siada and S. Hmood (Int. J. Electr. Power
  Energy Syst., 2015, doi:10.1016/j.ijepes.2014.12.017).

The compilation has no licence file, so it is not redistributed here, and neither is the
cleaned file `dga_clean.csv` that `analysis/build_dataset.py` derives from it. Ask the
compilation's authors before publishing either.

`analysis/build_dataset.py` keeps the 638 rows marked as a confirmed single fault with a
recorded cause, drops one row with more than two gases missing and eight exact repeats,
and splits the remaining 629 into a development pool (513) and the IEC TC 10 test set
(116). `firmware/DGA_ESP32_Test/test_vectors.h` holds the 116 IEC TC 10 gas values,
which are published in the paper cited above.
