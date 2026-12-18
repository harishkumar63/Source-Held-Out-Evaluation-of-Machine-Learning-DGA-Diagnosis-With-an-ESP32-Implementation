# Legacy prototype (not used in the paper)

The first version of the project, kept for the record:

- `dga_simulate.py` generates 4,000 synthetic DGA records from hand-set gas ranges
  (`dga_dataset.csv`).
- `dga_train.py` trains a random forest on them with a random 80/20 split.
- `dga_predict.py` combines that forest with a Duval Triangle.

It was replaced because synthetic records and a random split say nothing about real
transformers, and because its Duval Triangle zone limits were wrong. The pickled models it
writes (`*.pkl`) are not committed; run `dga_train.py` to recreate them.
