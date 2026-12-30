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

| Model | Year | Parameters | Training data        |
| :---- | :--- | ---------: | :------------------- |
| GPT-1 | 2018 |       117M | BooksCorpus          |
| GPT-2 | 2019 |       1.5B | WebText              |
| GPT-3 | 2020 |       175B | 300B training tokens |

This pattern raised an important question. If scaling improves language models, how should we allocate a fixed training budget between model size and dataset size to achieve the best performance?

Kaplan _et al._ proposed the first extensive study to this problem. In their paper **Scaling Laws for Neural Language Models**, they study how the cross-entropy loss $L$ scales as a function model size $N$, dataset size $D$, and compute in $C$ ($L(N,D,C)$). First showing that the compute is a deterministic function of $N$ and $D$ given by $FLOPs(N,D)=6DN$. Then the process is to train models of different sizes on datasets of different sizes and evaluate their final loss. To find the compute optimal allocation, they fix a compute budget $C$ and minimize the loss over $N$ and $D$ such that the compute budget is satisfied.

$$
N^*, D^* = \argmin_{N, D \text{ s.t. } FLOPs(N,D)=C} L(N, D, C)
$$

In their work they reach the conclusion that

## The allocation problem

Researchers began investigating these trade-offs and found relationships between model size, dataset size, training compute, and model performance. These relationships became known as **scaling laws**.
