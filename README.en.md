![NoFake](docs/assets/cover.png)

# NoFake v0.1.1

> An AI agent workflow for checking medical papers for data and image misconduct.

**[简体中文](README.md)** · [How to use it](#how-do-i-use-it) · [Get started](#getting-started) · [Real-world findings](#what-it-finds-three-issues-in-a-landmark-nature-paper-on-ferroptosis) · [Setup instructions for agents](AGENTS.md#首次配置由-agent-完成)

No coding required, and no squinting through spreadsheets or gel panels by hand. Send your AI agent a paper title, DOI, or link—when public evidence confirms an issue that affects a key result, it puts together **bilingual evidence posters** and matching **draft PubPeer comments** locally on your machine. Whether you ever post them is completely up to you.

## Why I built NoFake

Hi, I’m LagouSage (拉钩仙人).

A while back I watched a video by 耿同学讲故事, and it really hit home. Across biology, basic medicine, and the wider life sciences here in China, academic fraud has become frustratingly routine—people chasing grants, prestigious titles, and publications by doctoring numbers, splicing blots, and fabricating entire tables. It poisons the culture and genuinely slows down everyone trying to do real science.

More recently, seeing someone launch a fully automated fraud-detection platform got me thinking about what I could contribute as a medical student. In my spare time, I turned the hands-on methods I’d been using to check papers into NoFake—an automated review workflow built around **Codex** (and compatible with other AI coding agents that can run local commands).

Because medicine is my own field, **medicine and the life sciences** are where NoFake hits hardest. If you work in another discipline, feel free to give it a shot—I won’t promise every check fits your data out of the box, but most of the numerical verification and image-matching logic carries right over.

And I didn’t want a technical barrier getting in anyone’s way. Even if you have no idea where the download button is on GitHub, you just send your AI agent the link and let it handle the rest.

---

## What can it check?

The split of labor is simple: **local Python scripts handle the exact math and pixel crunching, while the AI agent reads the paper, inspects figures, and drives the investigation.** You don’t waste hours eyeballing spreadsheets, and you never rely on an LLM to do mental arithmetic.

Two core strengths do most of the heavy lifting:

### 1. Catching fabricated or doctored data

When a paper publishes raw source tables (Excel, CSV, TSV, etc.), local scripts run exact cell-by-cell checks for common signs of data manipulation:

- **Manual edits in spreadsheets:** columns shifted by a constant offset or multiplied by a fixed factor, copied blocks with a handful of tweaked cells, reversed or row-shifted reuse, and numbers stitched together across sheets or separate papers.
- **Computer-generated readings:** matching suspicious “experimental” columns against reference random number streams from NumPy, R, MATLAB, Python, Stata, and Excel—plus scanning workbooks for leftover `RAND` / `RANDBETWEEN` formulas.

### 2. Catching reused or altered images

Covers microscopy, histology, immunofluorescence, Western blots, and flow cytometry panels across both main figures and supplements:

- Uses feature registration and pixel-level comparison to flag reuse **within a single figure, across figures in the same paper, or across papers from the same lab**—even after cropping, rotation, flipping, scaling, or brightness/color tweaks.
- Masks out axes, text labels, and repeated layout templates, then pulls every suspect patch back to the original full-resolution scan for verification.

### Everything else it takes off your plate

- **Gathering public files:** hand it a title, DOI, link, or PI name and it will track down whatever published PDF, high-res figures, source data, and supplementary tables are publicly accessible.
- **Rechecking plots and statistics:** verifies means, SDs/SEMs, p-values, AUCs, and confusion matrices from source tables and vector figures—and checks for swapped legend labels or significance claims that flip when a couple of points change.
- **Packaging clean evidence:** once a finding checks out, the agent writes up a full report, annotates the exact cells in a copy of the Excel workbook, and prepares bilingual posters only for findings selected for public comment with matching, copy-ready PubPeer drafts—all saved locally.

---

## How do I use it?

Once NoFake is set up, just talk to your agent. Most people use it in one of three ways:

### 1. Check a single paper

Give it a DOI, title, or link (or drop in the PDF and supplements yourself if the article is paywalled):

> Check this paper `[DOI, title, or link]`. Gather the paper and any publicly available supplements, focusing on reused images and suspicious source data. Write an English report and generate bilingual evidence posters and draft PubPeer comments only for verified findings that affect a key result.

### 2. Audit a PI or research group

Some patterns only jump out when you line up several papers from the same lab side by side:

> Follow AGENTS.md to confirm the identity of `[PI name and institution]`. Select their key papers from recent years and review them in batches—check each paper individually first, then cross-check images and source data across papers.

### 3. Pre-check your own unpublished manuscript

Want to catch accidental figure mix-ups or spreadsheet errors before submitting a paper (or privately audit local files)? Put each paper’s files in its own subfolder under `workspace/inbox/` and send:

> Follow AGENTS.md to review the unpublished material in `workspace/inbox/`. Use only the local files I provided and don’t share them externally. Check all figures, source tables, and statistics, and list any errors, duplication, or calculations that don’t add up.

---

## Getting started

If you use **Codex** (or another AI assistant like Claude Code or Cursor that can access the web and run local commands), **you don’t need to download a ZIP or install Python or Git beforehand.** Just send it this prompt with the repository link:

```text
Please fully install and configure this medical paper review project on my computer.
https://github.com/LagouSage/NoFake
```

Your agent will download the repo, set up an isolated Python environment inside the folder, install dependencies, and run the built-in test demo. First-time setup needs internet access, and your agent may ask permission to download files or run commands. Once it tells you where NoFake is installed and confirms the demo passed, you can start handing it papers right away.

<details>
<summary><strong>Prefer to install it yourself?</strong> · Windows, macOS, and Linux scripts</summary>

After downloading the repository, run one command from the project root:

| Platform | Command |
| --- | --- |
| Windows PowerShell | `powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\setup.ps1` |
| macOS or Linux | `sh scripts/setup.sh` |

The [Windows](scripts/setup.ps1) and [Unix](scripts/setup.sh) setup scripts look for an existing Python 3.13 to create an isolated `.venv`. If none is found, they download and SHA-256-verify [uv](https://docs.astral.sh/uv/guides/install-python/), place a private Python 3.13 under `workspace/.runtime/`, and install the nine pinned dependencies from [requirements.txt](调查流程/数值核查/requirements.txt). No admin privileges and no changes to your system `PATH` are needed. For optional integrations (R, Excel, `.sav` files), see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

First-time setup runs a built-in synthetic demo automatically. Look for `PASS`, then open `workspace/demo/README.md` and `rng/逐点核对.html` to inspect the sample output. Re-running setup checks the environment without touching your notes and skips the demo if it already succeeded; set `NOFAKE_OFFLINE=1` to verify an existing setup offline, or run `python -B -X utf8 nofake.py demo` anytime to generate a fresh demo copy in a new directory.

If a download fails (GitHub Releases or PyPI unreachable; macOS/Linux also require `curl`, `openssl`, and `tar`), fix the connection and rerun setup—or simply paste the error to your agent. If setup flags a damaged or unfamiliar `.venv`, leave it intact and try a clean folder instead.

### Manual setup

If you already have Python 3.13 with `venv` and `pip` and want to wire it up manually in a fresh folder:

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -X utf8 nofake.py check
.\.venv\Scripts\python.exe -B -X utf8 nofake.py demo
```

**macOS or Linux**

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B -X utf8 nofake.py check
.venv/bin/python -B -X utf8 nofake.py demo
```

Once installed, the local tools and demo run completely offline.

</details>

<details>
<summary><strong>Command-line screening</strong> · Run the numerical scanner without an agent</summary>

Replace `python` below with `.\.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on macOS/Linux. The setup script already initializes `workspace/`; if you installed manually, run `nofake.py init` first (safe to rerun—it won’t overwrite existing notes).

Drop one subfolder per paper into `workspace/inbox/`, generate a draft manifest, review its sheets, units, ranges, and sample keys, then launch the scan:

```sh
python -B -X utf8 nofake.py init
python -B -X utf8 调查流程/数值核查/batch.py workspace/manifest.json --init workspace/inbox
python -B -X utf8 nofake.py scan workspace/manifest.json --out workspace/results
```

The CLI scanner works strictly on local files listed in the manifest (it doesn’t fetch papers by DOI). Each run creates a fresh `run-…/核查总览.md` index alongside `专项复核.md` (figure and targeted checks) and `随机数复核.md` (RNG checks). Exit code `2` **with a new index** means the scan finished with coverage gaps or missing inputs to inspect; if no new index appeared, check the terminal error first. Pass `--fresh` to ignore cached jobs and recompute from scratch. See [docs/guide.md](docs/guide.md) for input formats and limits.

</details>

---

## What it finds: three issues in a landmark Nature paper on ferroptosis

Rather than walking through toy spreadsheets, here is what NoFake actually turned up in [Bersuker et al.’s 2019 *Nature* paper on FSP1 and ferroptosis](https://www.nature.com/articles/s41586-019-1705-2). Below are three of the generated evidence posters paired with shortened PubPeer drafts—click any image to inspect the full resolution.

### 1. Two different lung cancer cell lines, 975 identical readings

Hand NoFake the Fig. 4 source workbook and it immediately flags a massive duplicate block: the H460 Cas9 control in Fig. 4d and the H1703 empty-vector control in Fig. 4e come from **two different lung cancer cell lines**, and **12 of the 13 dose labels don’t even match**—yet across all 13 doses, 3 wells, and 25 time points, all **975 readings are identical down to the last digit**.

Take the blue and red boxes highlighted below: the left is labeled **250 nM RSL3** and the right **64 nM RSL3**, and all 75 pairs match verbatim. By contrast, comparing the treatment blocks directly beneath those controls in the same sheets yields 0 matches out of 975.

[![The H460 and H1703 control blocks in Fig. 4d and 4e match at all 975 positions despite different dose labels in 12 of 13 groups](docs/assets/fsp1-controls-en.png)](docs/assets/fsp1-controls-en.png)

**Draft PubPeer comment (excerpt)** · [Fig. 4d and 4e](https://www.nature.com/articles/s41586-019-1705-2/figures/4) · [Source data](https://www.nature.com/articles/s41586-019-1705-2#MOESM10)

> Comparing the H460 Cas9 control in Fig. 4d (`Fig 4d!B4:AN28`) with the H1703 empty-vector control in Fig. 4e (`Fig 4e!B6:AN30`), all 975 readings match cell for cell in order even though they represent different lung cancer cell lines and 12 of the 13 dose labels differ. Which dataset was used to plot the empty-vector curve in Fig. 4e, and could the authors provide the original per-well measurements for H1703?

### 2. Three significance stars on the plot, 34 identical rows in the spreadsheet

In Extended Data Fig. 6a, a short bracket above the two `Cas9ctl` groups is marked with three asterisks (`***`). Yet when NoFake pulls up the published source sheet (`Fig E6a`), the DMSO group (`A3:A36`) and the RSL3-treated group (`C3:C36`) contain **the exact same 34 numbers in the exact same order**—both share a mean of `0.181620`, and recomputing the comparison from the published table gives `P = 1`. On top of that, the figure legend states 45 RSL3-treated cells, while the table only lists 34.

[![Extended Data Fig. 6a shows three stars above the two Cas9 groups. Columns A and C match in all 34 rows.](docs/assets/fsp1-cas9-en.png)](docs/assets/fsp1-cas9-en.png)

**Draft PubPeer comment (excerpt)** · [Extended Data Fig. 6a](https://www.nature.com/articles/s41586-019-1705-2/figures/10) · [Source data](https://www.nature.com/articles/s41586-019-1705-2#MOESM15)

> In Extended Data Fig. 6a, the bracket comparing the two Cas9 control groups is marked `***`. However, in source sheet `Fig E6a`, the DMSO group (`A3:A36`) and the RSL3 group (`C3:C36`) list the exact same 34 values in order, yielding a Bonferroni-adjusted P = 1 when recomputed from the published data. In addition, the legend reports 45 RSL3-treated Cas9 cells, whereas the sheet contains 34. Could the authors share the individual cell measurements used for the plot along with the statistical test for this comparison?

### 3. Two different experimental conditions, one gel lane

Here is what the image screening catches. Lower AP lane 4 in Fig. 2d is labeled `FSP1(G2A)–GFP`, while lower AP lane 1 in Extended Data Fig. 3c is labeled `FSP1–GFP` without emetine. Put the enlargements side by side and it isn’t just the main band near 37 kDa—both faint upper bands and the surrounding gel background line up tightly (`r = 0.9977` across registered pixels). Checking the uncropped scans on pages 2 and 3 of the supplement confirms that both lower panels come from the exact same lane, whereas their upper anti-FSP1 panels come from two adjacent, distinct lanes.

[![Lower AP lane 4 in Fig. 2d and lower AP lane 1 in Extended Data Fig. 3c share the band near 37 kDa and the surrounding background](docs/assets/fsp1-lane-en.png)](docs/assets/fsp1-lane-en.png)

**Draft PubPeer comment (excerpt)** · [Fig. 2d](https://www.nature.com/articles/s41586-019-1705-2/figures/2) · [Extended Data Fig. 3c](https://www.nature.com/articles/s41586-019-1705-2/figures/7) · [Uncropped blots](https://www.nature.com/articles/s41586-019-1705-2#MOESM1)

> In Fig. 2d, lane 4 of the lower AP panel is labeled `FSP1(G2A)–GFP`, whereas lane 1 of the lower AP panel in Extended Data Fig. 3c is labeled `FSP1–GFP` without emetine. The uncropped blots on pages 2 and 3 of the supplement show that both lower panels are cropped from the same lane, while the corresponding upper anti-FSP1 panels come from two different, adjacent lanes. Could the authors provide the original scans and loading order to clarify how the upper and lower lanes match up?

---

## Evidence and privacy

- **Everything stays local, nothing gets posted automatically.** By default, NoFake keeps papers, unpublished drafts, outputs, and PubPeer comments inside `workspace/` (ignored by Git). It never posts online or pushes case files back to the repo. Note that cloud-hosted coding agents may still send file contents to their provider—before checking unpublished manuscripts, verify your provider’s training and retention settings, or use a local agent if the files cannot leave your machine.
- **A match is a lead, not a verdict.** NoFake surfaces reproducible numerical patterns and exact image overlaps so you don’t miss them, but anomalies can have legitimate explanations—shared controls, unit conversions, disclosed simulations, or plotting jitter. Final interpretation always depends on the experimental design and the authors’ explanation.

---

## Latest update

### v0.1.1 · 2026-12-25

- **Local preview.** Review each English paragraph alongside its figures. Check for missing images, duplicate drafts and previous submissions.
- **Draft comparison.** Match earlier findings and attachments to the revised draft to catch omitted evidence. Check whether the text or figures changed after review.
- **More focused comments.** The review still covers all findings. Public drafts focus on issues that affect key results and can be verified from the original materials. They open with the specific discrepancy and avoid boilerplate and repeated questions.

---

## Project links and license

- **Full review instructions for agents:** [`AGENTS.md`](AGENTS.md) · [Full review](调查流程/01_全面调查.md) · [Source data checks](调查流程/02_公开原始数据取证.md) · [Reporting standards](调查流程/交付标准.md)
- **Further reading:** [Reviewer’s guide](docs/guide.md) · [Worked example](docs/demo.md)
- **License:** Original code and documentation are released under the [MIT License](LICENSE). Bundled components and dependencies keep their own licenses—see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
