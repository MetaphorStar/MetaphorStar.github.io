# MetaphorStar · ICLR 2027

**Image Metaphor Understanding and Reasoning with End-to-End Visual Reinforcement Learning**

[Project page](https://metaphorstar.github.io/) · [OpenReview](https://openreview.net/forum?id=O2ZUx1KvnA) · [ICLR paper](https://openreview.net/pdf?id=O2ZUx1KvnA) · [Training and evaluation code](https://github.com/MING-ZCH/MetaphorStar) · [Hugging Face](https://huggingface.co/collections/MING-ZCH/metaphorstar) · [Earlier preprint](https://arxiv.org/abs/2602.10575)

Chenhao Zhang, Yazhe Niu and Hongsheng Li

We turn a human interpretation of a picture into true–false claims about what is visible, what it implies and what a viewer might misread. **MetaphorGRPO** trains a vision-language model to judge one claim at a time. Its reward checks the answer and format, without a learned judge.

[![The MetaphorStar training loop, Qwen3-VL-8B before and after training, 7B transfer and supervised warmup.](assets/MetaphorStar-Fig2.png)](assets/MetaphorStar-Fig2.pdf)

The pixel art adapts [Rémi Lascault’s comic](assets/frog-prince.jpg) from Figure 1, a held-out example. The five answers illustrate how the reward works. On **Qwen3-VL-8B**, strict accuracy rises from **44% to 74%**. In the separate **7B** transfer study, visual reasoning gains 3.1 points on average and visual understanding gains 0.3. [Tables 5 and 6](https://openreview.net/pdf?id=O2ZUx1KvnA#page=6) give the full comparison.

[PDF](assets/MetaphorStar-Fig2.pdf) · [4K PNG](assets/MetaphorStar-Fig2.png) · [Original Figure 2](https://openreview.net/pdf?id=O2ZUx1KvnA#page=4)

## Explore the results

- [Try the comic](https://metaphorstar.github.io/#motivation) and inspect three labeled claims from the paper.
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

## Site maintenance

Serve this directory with a local static server or open [index.html](index.html) directly. The tables are present in the HTML, so the scores remain accessible without JavaScript. The website uses local styles, images and scripts. Keep the CSV files, displayed tables and downloadable figures aligned with [the research repository](https://github.com/MING-ZCH/MetaphorStar/tree/main/results).

[Citation and BibTeX](https://metaphorstar.github.io/#citation) · [Code license](LICENSE)

The site builds on [VISIONx at NYU](https://cambrian-mllm.github.io/) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The comic in Figure 1 is by Rémi Lascault.
