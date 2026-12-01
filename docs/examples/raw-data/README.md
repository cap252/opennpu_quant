# Raw data examples

These CSV tables show the [15-column format](../../reporting.md#the-15-column-table) that `report --table-profile opennpu_raw` writes ([Reports](../../reporting.md)). They come from saved evaluations of an earlier version and are not results of this release.

- `raw_data.csv`: two completed conditions from one full run on all 5,000 COCO images, FP32 and Sym/PT PoT AdaRound of YOLOv8n. Their source revision is empty. Current reports fill it when the revision is recorded.
- `raw_data.partial.csv`: ResNet-18 FP32 and Asym/PC PoT RTN from a three-sample run.
- [provenance.json](provenance.json): run and package provenance and the CSV file hashes.

The two tables come from separate runs and do not share FP32 denominators. The report commands normally also write `raw_data.metadata.json` and the headers of empty groups, which are omitted here.
