# ArguAna accuracy by input position

These saved-output diagnostics cover Qwen3-0.6B and Qwen2.5-7B-Instruct.
The same 190 eligible queries appear in three candidate shuffles, giving
570 observations per model and method. Accuracy is the fraction whose relevant
passage is ranked first, grouped by the relevant passage's input position.
Confidence intervals resample whole queries across their three shuffles
with 2,000 bootstrap samples and seed 42.

The two accuracy CSVs contain counts, accuracy and 95% intervals by position.
The two observation CSVs contain the corresponding query-level observations.
`arguana_rankings_self_removed.jsonl` contains the filtered output rankings and
the original input document IDs.

The self-match variant removes the document matching the query ID from each
saved output ranking and promotes the remaining documents. Inputs and their
position labels remain those seen during inference.

The [figures](../../figures/arguana_position_accuracy/) are available as PNG and SVG.
Run the [plotting script](../../../scripts/plots/plot_passage_position_accuracy.py)
from the repository root with the saved run directory and ArguAna qrels.

```bash
python scripts/plots/plot_passage_position_accuracy.py \
  results/runs/table1-order/sample250-seed42 path/to/arguana-qrels.tsv /tmp/arguana-plots
python scripts/plots/plot_passage_position_accuracy.py \
  results/runs/table1-order/sample250-seed42 path/to/arguana-qrels.tsv /tmp/arguana-plots --remove-self
```

The script writes CSV, JSONL and figure files into its output directory.
The committed CSVs and JSONL live here, and the figures live in the linked
figure directory.
