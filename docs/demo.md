# Worked Example (Synthetic Demo)

[English Home](../README.en.md) · [中文首页](../README.md) · [Demo Generator](../scripts/demo.py)

> 中文读者可直接参考[原表核查指南](../调查流程/数值核查/使用说明.md)与[识别方法与合成示例](../调查流程/识别方法与合成示例.md)。

Want to see the local Python tools run end-to-end without supplying a real paper? Run this from the project root:

```sh
python -B -X utf8 nofake.py demo
```

This generates **two purely fictional workbooks** (`P01/data.xlsx` and `P02/data.xlsx`) from fixed random seeds—nothing comes from a real publication. On the first run, outputs go to `workspace/demo/` (if that folder already exists, NoFake writes to a fresh `workspace/demo-…/` folder and prints its exact path).

Each workbook has a single sheet called `Data`, with sample IDs in column `A` and readings in columns `B` through `D`. Because the two papers use independent ID spaces, cross-paper comparisons run in row order (forward or reversed). Start by opening the generated `README.md` inside the demo folder.

## 1. Checking a constant shift with two exceptions

In `P01`, columns `B` and `C` (`B2:C33`) follow a fixed offset: `C = B + 0.375`. When the locked-rule verifier reads the raw decimal values straight from the workbook, **30 of the 32 rows match with zero error**, leaving two clear exceptions:

| `P01` Cells | `B` | Predicted (`B + 0.375`) | Actual `C` | Residual (`C − Pred`) |
| --- | ---: | ---: | ---: | ---: |
| `B13` / `C13` | 28.750 | 29.125 | 30.125 | +1.000 |
| `B27` / `C27` | 19.875 | 20.250 | 19.750 | −0.500 |

You can pull those exact rows out of `verified/cells.jsonl` by filtering for `id=shift` and `status=mismatch`. In a real paper, your next step would be to check what columns `B` and `C` actually represent, whether a baseline shift or unit conversion was disclosed, and which figure plots them.

## 2. Other patterns planted in the demo

The same run exercises cross-paper reuse, a negative control, a swapped figure legend, and a computer-generated sequence:

| Check | Planted relationship | Expected result |
| --- | --- | --- |
| **Cross-paper scaling** | `P02!B2:B33 = 1.25 × P01!B2:B33` | 32 / 32 exact matches |
| **Reversed copy with edits** | `P01!B2:B33` vs `P02!D33:D2` | 29 / 32 exact matches (exceptions at `P02` `D25`, `D16`, `D6`) |
| **Negative control** | `P02!C2:C33` vs `1.25 × P01!B2:B33` | 0 / 32 matches |
| **Swapped legend** | `P02` Panel A (two 8-point series vs `B2:B9` and `C2:C9`) | Unambiguous swap (`B ↔ C`) recovered and replayed |
| **Disclosed RNG stream** | `P01!D2:D33` = `round(18 + 2Z, 6)`, NumPy `RandomState(42)` | 32 / 32 exact matches, zero exceptions |

To inspect the RNG match visually, open `rng/逐点核对.html` in your browser. Click any dot to see its cell address, raw value, predicted value, and residual—for example, `P01!D2` is `18.993428` and `D3` is `17.723471`. The viewer also links to an annotated Excel copy that preserves the original layout. Because `P01` explicitly marks this sheet as simulated data in the manifest, the match is expected—in a real audit, you always verify whether the paper disclosed simulation or resampling.

For the swapped-legend panel check, open `专项复核.md` and follow the candidate ID to its point-by-point page. This synthetic demo supplies pre-recorded panel readings; for real PDFs and bitmaps, see the [figure & numerical audit guide](../调查流程/数值核查/图表与数值专项.md). Note that during the demo, the initial scanner only reads `manifest.json` (never the answer key), while the locked-rule verifier checks `rules.json` independently. Since these datasets are synthetic, treat them as a walkthrough and sanity check—not a benchmark for real-world detection rates.

## 3. Re-running discovery vs. verification by hand

If you want to try the two stages separately (always point `--out` to a fresh directory):

```sh
python -B -X utf8 nofake.py scan workspace/demo/manifest.json --out workspace/demo/rescan --fresh
python -B -X utf8 调查流程/数值核查/verify.py workspace/demo/rules.json --out workspace/demo/recheck
```

The first command re-runs blind discovery across the spreadsheets and flags any coverage gaps; the second skips discovery altogether and tests only the fixed equations in `rules.json`, writing a full cell-by-cell log.
