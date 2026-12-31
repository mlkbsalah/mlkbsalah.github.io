---
layout: post
title: "Scaling laws of LLMs"
date: 2026-12-30 00:00:00 +0000
description:
tags:
  - llm
  - pretraining
---

# Introduction

The introduction of the transformer architecture in 2017 changed how neural language models could be trained. Earlier architectures, such as recurrent neural networks, processed tokens sequentially during training. Transformers used self-attention to process tokens in parallel, making much better use of the matrix operations performed by GPUs.

This made it possible to train increasingly large language models on increasingly large datasets. As researchers scaled up their models and training data, they observed a consistent pattern. Larger models generally achieved better performance when given sufficient data and compute.

The first three generations of GPT illustrate this trend.

| Model | Year | Parameters | Tokens               |
| :---- | :--- | ---------: | :------------------- |
| GPT-1 | 2018 |       117M | BooksCorpus          |
| GPT-2 | 2019 |       1.5B | WebText              |
| GPT-3 | 2020 |       175B | 300B training tokens |

This pattern raised an important question. If scaling improves language models, how should we allocate a fixed training budget between model size and number of training tokens to achieve the best performance?

Kaplan et al. proposed the first extensive study to this problem. In their paper, they study how the cross-entropy loss $L$ scales as a function of model size $N$, the number of training tokens $D$, and compute $C$ (number of FLOPs). Their study is quite extensive and establish multiple empirical results from which two most important results are

- **Scaling Laws**: $L$ is a power law for each of $N$,$D$ and $C$ when not limited by the other two scale factors.
- **Compute-Optimal Training**: Given a fixed compute budget $C$, compute-optimal training scales model size $N$ faster than training tokens $D$:
  $$
  N_{opt} \propto C^{0.73}, \qquad D_{opt} \propto C^{0.27}
  $$
  In other terms, most additional compute should go toward larger models and stopping before loss convergence.

This claim was later challenged in the paper by Hoffmann et al. Where they showed that when scaling compute, training data and model size should grow equally. We will base all further experiments on the protocol of Hoffmann et al. and will finish with a qualitative comparative analysis on why the two papers based on the works of Porian et al.

# Reproducing the scaling laws

Thanks to Andrej Karpathy i am the lucky owner of a GPT-2 (124M) like model that I named GPTino. Wanting to keep up with recent advances in LLMs, I had turned it into a test bed for architectural changes. However some of these changes did not produce the expected improvement due to the scale of the model. I decided therefore to see how GPTino would scale and what each improvement buys in terms of performance.

🚧WIP🚧

## <!--For this study i adopted the protocol of Hoffmann et al. what this means is:

- --->

# References

- [Training Compute-Optimal Large Language Models](https://arxiv.org/pdf/220.15556)
- [Scaling Laws for Neural Language Models](https://arxiv.org/pdf/2001.08361)
- [Resolving Discrepancies in Compute-Optimal Scaling of Language Models](https://arxiv.org/pdf/2406.19146)
