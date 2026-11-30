# FinQA dev: official vs corrected labels

Audited 80 items (blind to model outputs): 39 official label confirmed, 33 corrected, 8 ambiguous (excluded). Corrections: `data/labels/finqa_dev_corrections.jsonl`.

| run | n (official) | raw % official | n (corrected) | raw % corrected | prog % official | prog % corrected |
|---|---|---|---|---|---|---|
| q35-0.8b_base_direct_smoke20 | 20 | 10.0 | 20 | 10.0 | 5.0 | 5.0 |
| q35-0.8b_base_direct_val100 | 100 | 6.0 | 99 | 6.1 | 1.0 | 1.0 |
| q35-0.8b_sft_direct_val100 | 100 | 45.0 | 99 | 46.5 | 53.0 | 54.5 |
| q35-9b_abl_finqa1200_synth400_direct_finqa_dev | 883 | 73.6 | 875 | 76.1 | 74.6 | 76.8 |
| q35-9b_abl_finqa1600_direct_finqa_dev | 883 | 74.9 | 875 | 77.5 | 75.5 | 78.1 |
| q35-9b_base_cot_val100 | 100 | 65.0 | 99 | 70.7 | 27.0 | 28.3 |
| q35-9b_base_direct_finqa_dev | 883 | 61.7 | 875 | 64.1 | 41.6 | 43.8 |
| q35-9b_grpoinit_sft1600_direct_val300 | 300 | 72.7 | 298 | 75.5 | 73.3 | 76.2 |
| q35-9b_sft_direct_finqa_dev | 883 | 76.0 | 875 | 78.9 | 77.7 | 80.5 |
| q38-27b-4bit_base_direct_finqa_dev | 883 | 75.0 | 875 | 77.8 | 45.0 | 46.5 |
