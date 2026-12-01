# PDF-to-answer benchmark results

Six synthetic, single-page PDFs, 30 questions, and one shared retrieval pipeline. The results measure grounded exact match: the answer and top-ranked source page both have to be correct.

## Deterministic answerer

[Per-question results](results/results-deterministic.json)

| Parser | Tables | Two-column text | Scans | Total | Correct page at rank 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyMuPDF native text | 0/10 | 10/10 | 0/10 | 10/30 | 20/30 |
| Docling | 10/10 | 10/10 | 10/10 | 30/30 | 30/30 |
| Independent parser | 10/10 | 4/10 | 4/10 | 18/30 | 30/30 |

## Qwen2.5 0.5B via Ollama

[Per-question results](results/results-qwen2.5-0.5b.json)

| Parser | Tables | Two-column text | Scans | Total | Correct page at rank 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyMuPDF native text | 2/10 | 5/10 | 0/10 | 7/30 | 20/30 |
| Docling | 7/10 | 4/10 | 1/10 | 12/30 | 30/30 |
| Independent parser | 7/10 | 3/10 | 5/10 | 15/30 | 30/30 |

## Parsing time

First-document times include cold model initialization and downloads. The median of the remaining five documents describes this run, with a mix of formats.

| Parser | First document | Median of remaining five |
| --- | ---: | ---: |
| PyMuPDF native text | 0.003 s | 0.001 s |
| Docling | 178.075 s | 1.110 s |
| Independent parser | 192.431 s | 11.053 s |

## What broke

- **Native text loses structure.** Cedar's table puts the region names and the two deadline columns in separate sequences. The right page ranked first for every table question, but the deterministic answerer could not tie a region to its standard deadline. Both image-only PDFs produced empty native text.
- **Markup can change which page wins.** With raw extraction indexed, the independent parser retrieved Ash first for all ten Cedar and Maple table questions even though those pages were present in the top three. Stripping markup for retrieval changed correct-page-at-1 from 20/30 to 30/30 and grounded deterministic answers from 8/30 to 18/30. The answerer still received the original extraction in both runs. See the [raw-index ablation](results/results-deterministic-raw-index.json).
- **The independent parser made false table detections.** On Birch, for example, it represented the standard deadline for Aster in two HTML cells, `Aster: 49` and `days (standard)`. That broke the labeled-text answer rule even with the right page retrieved. Plain native text answered that question correctly.
- **Correct evidence does not guarantee a correct generated answer.** With Docling, the model retrieved the right page every time but returned only 12 correct answers. For Willow's Aster question, it returned the extended deadline of 115 days instead of the standard deadline of 68 days. On this fixture set the independent parser gave the small model more correct answers than Docling despite doing worse with the deterministic answerer.

## Scope

These results come from six synthetic pages with deliberately repeated layouts and question wording. The deterministic answerer knows the fixture's row and prose formats, so its score measures whether those formats survived extraction. The generated-answer run used the same Qwen2.5 0.5B tag and greedy settings throughout. The native baseline has OCR disabled while the structured parsers enable it. These comparisons measure the complete parser configurations and do not isolate OCR, layout detection, or table reconstruction individually.

Runtime: macOS arm64, Docling 2.151.1, PyMuPDF 2.1, Transformers 5.24.0, Torch 2.15.0, RapidOCR 3.10.0.
