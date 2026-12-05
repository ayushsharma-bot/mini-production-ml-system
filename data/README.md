# data/

Created by `python -m src.data_pipeline` (not committed: the raw file is 102 MB, above GitHub's limit).

- `raw/creditcard.csv`: downloaded from the public mirror in `src/config.py`, SHA-256 verified
- `processed/{train,val,test}.parquet`: deduplicated, temporally split partitions
