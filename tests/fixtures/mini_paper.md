<!-- SYNTHETIC TEST INPUT. This paper was written for the test suite. It describes no real work, and its numbers, method and references are invented. Used only by tests/integration/test_ollama_e2e.py. -->

Lexical Overlap Filtering for Short Text Classification

Anonymous submission

# Abstract

Short text classifiers are often trained on noisy, automatically collected labels. We study a simple filter that removes training examples whose text overlaps heavily with examples of a different label. On two short text benchmarks, the filter removes about eight percent of the training data and improves macro F1 by 1.4 points on average. The method needs no extra model and adds under one minute of preprocessing. We release our code and the list of removed examples.

# 1 Introduction

Labels for short texts such as product titles, search queries and headlines are frequently produced by heuristics, distant supervision or crowd workers with little context. Such labels contain errors, and classifiers trained on them learn those errors. Many noise handling methods train auxiliary models or change the loss function, which makes them costly to tune and hard to reproduce.

We ask a narrower question: can a cheap lexical filter, applied once before training, remove enough label noise to help a standard classifier? Our filter compares every pair of training examples with a token overlap score. When two examples are nearly identical but carry different labels, at least one label is likely wrong, so the filter drops the example whose label disagrees with the majority of its near neighbours.

Our contributions are: (1) a filtering rule with a single threshold; (2) experiments on two benchmarks with three random seeds; and (3) an analysis of which examples the filter removes.

# 2 Method

Let each training example be a pair of a text and a label. We lowercase each text, split it on whitespace and punctuation, and represent it as a set of tokens. For two examples we compute the Jaccard overlap of their token sets. Two examples are neighbours when their overlap is at least a threshold t. We set t to 0.8 using the development set of the first benchmark and keep it fixed for the second benchmark.

For each example we collect its neighbours. If more than half of the neighbours have a label that differs from the example's own label, the example is removed. Examples without neighbours are always kept. To avoid comparing all pairs, we index examples by their rarest token and compare only examples that share it; this keeps preprocessing under one minute for 200,000 examples on a single CPU core.

After filtering, we fine-tune a pretrained transformer classifier with a learning rate of 2e-5, a batch size of 32 and 3 epochs. All hyperparameters except t follow the defaults of the original classifier paper and were not tuned.

# 3 Experiments

We use two public short text benchmarks: a product title dataset with 24 categories and a news headline dataset with 8 categories. Both have official train, development and test splits, which we use unchanged. We compare training on the full data with training on the filtered data. Each configuration is run with three random seeds, and we report the mean and standard deviation of macro F1 on the test split.

On the product title dataset the filter removes 7.9 percent of the training examples, and macro F1 rises from 81.2 (0.4) to 82.9 (0.3). On the headline dataset it removes 8.3 percent, and macro F1 rises from 74.5 (0.6) to 75.6 (0.5). A random filter that removes the same number of examples lowers macro F1 on both datasets, so the gain is not explained by the smaller training set alone.

We manually inspected 100 removed examples from each dataset. In 71 and 64 of them respectively, the removed label was wrong. Most remaining removals were genuinely ambiguous texts that fit two categories.

# Limitations

The filter only detects noise among near duplicate texts, so it cannot help with mislabelled examples that have no close neighbour. We evaluated English data only, and token overlap may behave differently for languages without whitespace tokenization. Three seeds give a rough estimate of variance, and the gains on the headline dataset are close to one standard deviation. Our manual inspection was done by the authors and was not blind to the filter's decision.

# References

[1] A. Author and B. Author. 2019. Learning with noisy labels for text classification. In Proceedings of a Synthetic Conference, pages 1-10.

[2] C. Author. 2020. A survey of label noise in natural language processing. Journal of Invented Results, 12(3):45-67.

[3] D. Author, E. Author and F. Author. 2021. Pretrained transformers for short text. In Proceedings of Another Synthetic Workshop, pages 11-20.
