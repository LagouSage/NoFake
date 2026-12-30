# Reviewer’s Guide

## Local comment checks in NoFake v0.1.2

Keep the full review in the private workspace. Select findings that affect a key result and can be checked against public records. Describe the discrepancy first. Include the relevant labels, coordinates or cell ranges. Omit generic requests and speculation about intent.

Follow the [bilingual draft template](../调查流程/PubPeer/评论与上传.md). From the repository root, run the following commands with paths relative to your private workspace.

```sh
python -B -X utf8 调查流程/PubPeer/prepare.py paper --out PubPeer_review
python -B -X utf8 调查流程/PubPeer/reconcile.py reassessment
```

The first command builds a local preview for a new batch. Omit `--out` to check only. The second checks a separately prepared inventory of earlier findings, attachments and revised drafts. Use `--workspace PATH` for a custom directory. Neither command posts anything.

[English Home](../README.en.md) · [Worked Example](demo.md) · [Full Agent Protocol (Chinese)](../AGENTS.md)

## A real review is more than running a scanner

Before running any script, start with the paper’s claim, the data supposed to back it up, and what counts as an independent replicate. Six columns in a spreadsheet for a three-replicate experiment might just be two technical readings per biological replicate—write down that design before reading anything into apparent repeats. If you have an independent cohort or validation batch, set it aside before exploring the main data.

1. **Pin down the exact sources.** Check the published article, any formal corrections, and all attachment versions. Record where each file came from along with its SHA-256 hash, and always keep the originals untouched. In multi-paper audits, give every paper a stable ID and note any disclosed shared cohorts or controls.
2. **Inspect figures in context.** Map each panel to its page, source image, and experimental condition. When checking suspected image reuse, fit the alignment on one distinctive region and verify it on separate, held-out texture—never on text labels, scale bars, or shared publisher templates. Save the original crops and transformation parameters.
3. **Check source tables in parallel.** Start with the big patterns: exact copies, constant offsets, fixed scale factors, and copied blocks with a few edited cells. Test both forward and reversed order, then align by verified sample keys. Independently check formulas, controls, and reported summary stats—a chart that reproduces cleanly can still be plotted from the wrong column.
4. **Independently replay strong leads.** Lock the formula, cell pairing, tolerance, and denominator, then re-read the original files from scratch. Report every exception, plausible alternative explanation, and missing file. For major findings, have someone else (or a fresh pass from the raw files) locate and recompute the result independently.
5. **Document findings and gaps separately.** Tie every finding to its exact figure or table, checked cells, calculation, and affected claim. Keep a separate log of excluded explanations and incomplete checks, and re-verify affected findings whenever an author releases a revised supplement.

## Setting up a manifest

All file paths inside `manifest.json` are resolved relative to the manifest’s own folder. Here is a minimal example for your own files (or run the [worked example](demo.md) to generate a complete runnable manifest automatically):

```json
{
  "papers": [
    {
      "id": "P01",
      "files": [{
        "path": "inbox/P01/measurements.xlsx",
        "sheets": [{"name": "Data", "range": "B2:D33", "key": "A", "key_space": "study-one"}]
      }],
      "figures": ["inbox/P01/paper.pdf"]
    },
    {"id": "P02", "files": [], "gaps": ["Individual measurements unavailable"]}
  ]
}
```

A few practical rules when editing a manifest:

- **Spreadsheets (`files`):** Supports `.xlsx`, `.xlsm`, `.xls`, `.csv`, `.tsv`, and `.gz`-compressed CSV/TSV. List each workbook once and put multiple blocks under its `sheets` array. Only share a `key_space` across sheets or papers when they genuinely use the same ID system—matching row numbers alone do not mean matching subjects.
- **Figures (`figures`):** Accepts PDFs, SVGs, and standard raster images. Including a PDF doesn’t guarantee every panel can be extracted automatically; for tricky plots, add calibrated measurements under `audit`, and extract PDF text tables separately.
- **Summaries, AI models, and targeted checks (`summary` / `model` / `audit`):** Pass a curated [summary CSV](../调查流程/数值核查/汇总核查.md) (preserving reported trailing zeros, including `prf1` and `average` for CS/ML tables) to check reported totals, p-values, AUCs, or precision/recall/F1/mIoU tables; attach `model` (or run `nofake.py model`) for [split leakage, per-sample OOF vs fold-mean metrics, static AST code, and zero-execution checkpoint checks](../调查流程/数值核查/模型与划分核查.md); and use `audit` to register specific panels or sensitivity tests (see the [figure & numerical audit guide](../调查流程/数值核查/图表与数值专项.md)).
- **Batches and caching:** Give each review its own output folder. For `n` papers, the batch creates `n` single-paper jobs and `n(n−1)/2` cross-paper pair jobs; when adding a new batch later, keep earlier papers in the manifest so they cross-check properly. Caching verifies code, inputs, and config—pass `--fresh` whenever you want a clean recomputation.
- **RNG scan depth:** Defaults to `standard`. Switch to `quick` for fast trials, or `deep` for a much larger reference library (which uses significantly more RAM).

## Reading the output in order

Every scan writes a timestamped `run-…/` directory alongside `jobs/`. Walk through the outputs in this order:

| File or script | What to look for |
| --- | --- |
| `核查总览.md` | Top-level index covering every paper and paper pair—open every link, including jobs with zero hits, to check for coverage gaps. |
| `专项复核.md` | Automatic and registered figure/table checks, comparing stated methods against alternatives, residuals, and limits. |
| `随机数复核.md` | Formula alerts and reference RNG stream hits, along with exact cell ranges and whether simulation was disclosed. |
| `run.json`, `jobs/…/coverage.json` | File hashes, effective denominators, budget caps hit, and missing inputs. |
| `review.py`, `audit_review.py` | Pull full cell-level details for one candidate ID, export a TSV, or replay a registered audit task. |
| `verify.py`, `rng_verify.py`, `review_html.py` | Re-run a locked rule from the raw files, verify an RNG match, and open an interactive point-by-point HTML viewer locally. |

## When basic column checks aren’t enough

| What you’re seeing | Follow-up tool |
| --- | --- |
| Shifted rows, transposed tables, or copied sub-blocks | [mosaic.py](../调查流程/数值核查/跨轴补查.md) and [blocks.py](../调查流程/数值核查/矩形复算.md) |
| Matching rules interrupted by inserted/deleted rows, or heavy rounding | [chains.py](../调查流程/数值核查/跳行复核.md) and [rounded.py](../调查流程/数值核查/舍入关系.md) |
| Very small replicate groups (3–6 repeats per group) | [repeats.py](../调查流程/数值核查/短组重复.md) |
| Huge dense matrices hitting default search budgets | [matrix.py](../调查流程/数值核查/大矩阵.md) plus explicit coverage review |
| AI/CS split leakage, OOF vs fold-mean metrics, archived code, or checkpoints | [model_audit.py](../调查流程/数值核查/模型与划分核查.md) (`nofake.py model`) |
| Surprisingly clean scan (zero hits) | Double-check axes, masks, and minimum lengths, then run positive and negative controls with [sensitivity.py](../调查流程/数值核查/使用说明.md). |

For final deliverables—bilingual PubPeer drafts, evidence posters, annotated Excel copies, and how to archive negative findings—see the [reporting protocol](../调查流程/交付标准.md). Keep all real case files inside your local workspace and review every draft and image carefully before sharing anything publicly.
