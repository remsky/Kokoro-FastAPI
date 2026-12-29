# Normalizer report

Reads the same lines through the English normalizer before and after a change, and lists the readings that differ. It shows what changed, not whether either reading is right.

```bash
uv run --extra test --extra cpu python scripts/normalizer_report/report.py --base origin/master --head HEAD
```

Compares commits, so uncommitted edits are not included. `--head` is compared with the commit it branched from.

## Inputs

One line each in `inputs/`, add any text that has read badly.

- `modern.txt`: everyday text and strings from past issues
- `nemo.txt`: written forms from the English test cases of [NeMo-text-processing](https://github.com/NVIDIA/NeMo-text-processing) at `f884147` (Copyright NVIDIA, Apache-2.0), expected readings removed and duplicates dropped
- `prose.txt`: sentences from three public domain books on Project Gutenberg (#10136, #29558, #65061)
