# Data Preparation

Set one parent directory containing the three datasets:

```text
<DATA_ROOT>/
├── Food101/
│   ├── images/{train,test}/...
│   ├── class_idx.json
│   ├── text.json
│   └── split.json
├── hateful_memes/
│   ├── img/...
│   ├── train.jsonl
│   ├── dev.jsonl
│   └── test.jsonl
└── mmimdb/
    ├── dataset/
    │   ├── <sample-id>.jpeg
    │   └── <sample-id>.json
    └── split.json
```

The Hateful Memes test JSONL must contain labels. The experiments used the
`test_seen` labels distributed with the challenge data.

Create the Arrow files used by the dataloader:

```bash
Activate the environment created in [Installation](README.md#installation) and run the commands from the repository root.

bash scripts/preprocess.sh food101 <DATA_ROOT>
bash scripts/preprocess.sh hatememes <DATA_ROOT>
bash scripts/preprocess.sh mmimdb <DATA_ROOT>
```

Each dataset directory must then contain `train.arrow`, `val.arrow`, and
`test.arrow`. The fixed missing-modality masks used for the reported
experiments are already provided under `assets/missing_tables/`; the
reproduction scripts use these masks directly and do not regenerate them.
