# MetaphorStar · ICLR 2027

**Image Metaphor Understanding and Reasoning with End-to-End Visual Reinforcement Learning**

[Project page](https://metaphorstar.github.io/) · [OpenReview](https://openreview.net/forum?id=O2ZUx1KvnA) · [ICLR paper](https://openreview.net/pdf?id=O2ZUx1KvnA) · [Training and evaluation code](https://github.com/MING-ZCH/MetaphorStar) · [Hugging Face](https://huggingface.co/collections/MING-ZCH/metaphorstar) · [Earlier preprint](https://arxiv.org/abs/2602.10575)

Chenhao Zhang, Yazhe Niu and Hongsheng Li

[Figures and tables](https://metaphorstar.github.io/figures.html) · [Download the complete collection](assets/MetaphorStar-Figures-and-Tables.pdf)

[![A princess kisses a frog. The frog stays the same, but spots appear on her face. Four true–false questions test what changed and how the ending pokes fun at fairy-tale expectations. Comic by Rémi Lascault.](assets/Teaser.png)](assets/MetaphorStar-Fig1.pdf)

[Figure 1 · PDF](assets/MetaphorStar-Fig1.pdf) · [4K PNG](assets/Teaser.png) · [All 18 statements](assets/tables/MetaphorStar-Table21.pdf) · [Try the questions](https://metaphorstar.github.io/#comic-quiz)

We turn a human interpretation of a picture into true–false claims about what is visible, what it implies and what a viewer might misread. **MetaphorGRPO** trains a vision-language model to judge one claim at a time. Its reward checks the answer and format, without a learned judge.

[![The MetaphorStar training loop, Qwen3-VL-8B before and after training, MMMU test results at 7B and 32B, and the 7B warmup study.](assets/MetaphorStar-Fig2.png)](assets/MetaphorStar-Fig2.pdf)

[Rémi Lascault’s comic](assets/frog-prince.jpg) is the held-out example in Figure 1. The [reference answer](https://github.com/MING-ZCH/Let-Androids-Dream-of-Electric-Sheep/blob/1605e7e6b8bad38920a6a60835a6a2f90cd2236c/evaluation/II-Bench.json#L1203-L1233) and [corresponding true–false item](https://huggingface.co/datasets/MING-ZCH/TFQ-Bench-Lite/viewer/default/test?row=400) both address the gap between fairy tales and reality. The five sample answers illustrate the reward. **MetaphorBench-Lite** tests 50 entries. **High-Level Bench-EN** asks about those same entries using multiple choice and open responses. Of the 1,434 entries in the Full pool, [1,236 are held out](https://openreview.net/pdf?id=O2ZUx1KvnA#page=7) from Lite training.

On **Qwen3-VL-8B**, strict accuracy rises from **44% to 74%**. In a separate experiment with Qwen2.5-VL, **MMMU (test)** rises from 42.0 to 48.8 at 7B and from 33.6 to 49.8 at 32B. At 7B, the average gain is 3.1 points across ten visual reasoning scores and 0.3 across fourteen visual understanding scores. [Tables 5 and 6](https://openreview.net/pdf?id=O2ZUx1KvnA#page=6) give the full comparison.

[PDF](assets/MetaphorStar-Fig2.pdf) · [4K PNG](assets/MetaphorStar-Fig2.png) · [Original Figure 2](https://openreview.net/pdf?id=O2ZUx1KvnA#page=4)

## Explore the results

- [Try the comic](https://metaphorstar.github.io/#motivation) and inspect four labeled claims from the paper.
- [Check the data splits](https://metaphorstar.github.io/#data) and download the [3B, 7B and 32B models](https://metaphorstar.github.io/#models).
- [Compare 37 models](https://metaphorstar.github.io/#experiments) on true–false judgments, six-way selection and open responses.
- [Inspect the ablations](https://metaphorstar.github.io/#analysis) on supervised warmup, training set size, reward design and backbones.

The main 7B run uses 984 propositions from 100 images. Strict accuracy rises from **28% to 70%** on MetaphorBench and **39.4% to 71.9%** on a larger held-out pool. A strict item passes only when every proposition is correct.

## Data behind the figures

| Source | Download | Interpretation |
| --- | --- | --- |
| Tables 5 and 19 | [Main results](results/metaphorbench.csv) | 32 baselines and 5 trained models on the same 50 entries |
| Table 7 | [Larger evaluation](results/held-out.csv) | Strict and per-proposition accuracy, 1,236 entries |
| Figure 3 | [Transfer and image controls](results/external.csv) | GoFigure and CII-Bench |
| Table 6 | [Visual benchmarks](results/visual-benchmarks.csv) | 10 reasoning and 14 understanding scores |
| Table 8 | [Training data](results/data-scaling.csv) | Separate 7B scaling runs |
| Table 9 and §6.5 | [Training strategies](results/training-strategies.csv) | 7B accuracy, open-response scores and policy entropy |

[All 21 tables as JSON](results/tables.json) · [Reported changes including the overall mean](results/visual-reported.csv) · [Significance bounds](results/significance.csv)

## Site maintenance

Serve this directory with a local static server or open [index.html](index.html) directly. The tables are present in the HTML, so the scores remain accessible without JavaScript. The website uses local styles, images and scripts. Keep the CSV files, displayed tables and downloadable figures aligned with [the research repository](https://github.com/MING-ZCH/MetaphorStar/tree/main/results).

[Citation and BibTeX](https://metaphorstar.github.io/#citation) · [Code license](LICENSE)

The site builds on [VISIONx at NYU](https://cambrian-mllm.github.io/) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The comic in Figure 1 is by Rémi Lascault.
