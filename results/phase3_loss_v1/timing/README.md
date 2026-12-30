# Raw timing files

The raw files of all 14,076 runs are packed in two ZIPs, one per stage. Each run has `request.json`, `stdout.jsonl` and `stderr.txt`.

| ZIP | Runs | Files | SHA-256 |
|---|---|---|---|
| `stage1-attempts.zip` | 4,590 | 13,770 | `783baabce492ba390bdff3def84758d2aadd3c31fc46cc656db8e1863eca4466` |
| `stage2-attempts.zip` | 9,486 | 28,458 | `15d385f927a12d123912c204bd993b69247f03b99104405b28df246baf02254a` |

The `verify` command and the resume check need the unpacked files. Run these from the repository root to put them back in their original places:

```powershell
python -m zipfile -e results/phase3_loss_v1/timing/stage1-attempts.zip .
```

```powershell
python -m zipfile -e results/phase3_loss_v1/timing/stage2-attempts.zip .
```

The hash of each raw file is in the `journal.jsonl` of its stage and in `../artifact_manifest.json`. That manifest was written before packing, so it lists the unpacked files and not the ZIPs or this page.
