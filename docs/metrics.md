# Metrics

[← Back to the README](../README.md)

- [Classification](#classification)
  - [The positive class](#the-positive-class)
  - [More than two classes](#more-than-two-classes)
  - [Probabilities: ROC and log loss](#probabilities-roc-and-log-loss)
- [Regression](#regression)
- [Clustering](#clustering)
- [Which metric?](#which-metric)

Each metric takes the true values and the predictions as Arrays, the same length, from any model
(or none: they are just Arrays). A Series, or one-hot rows, work too.

## Classification

| | |
|---|---|
| `Learn accuracy(y, p)` | the fraction predicted right |
| `Learn confusionMatrix(y, p, opts)` | `#{labels, matrix}`: `matrix at(a) at(b)` counts the rows with true label `labels at(a)` predicted as `labels at(b)`; `labels` are the classes in `y` and `p`, sorted, or `opts`' `labels` |
| `Learn precision(y, p, opts)` | of the rows predicted positive, the fraction that are |
| `Learn recall(y, p, opts)` | of the rows that are positive, the fraction predicted so |
| `Learn f1(y, p, opts)` | the harmonic mean of precision and recall: high only when both are |
| `Learn report(y, p)` | each class's precision, recall, f1 and support, then accuracy and the averages, as text |

```clay
import("learn")
y = [1, 0, 1, 1, 0, 1]
p = [1, 0, 0, 1, 1, 1]
Learn accuracy(y, p)                     // => 0.6666667
(Learn confusionMatrix(y, p)) get("matrix")   // => [[1, 1], [1, 3]]
Learn precision(y, p)                    // => 0.75
Learn recall(y, p)                       // => 0.75
Learn f1(y, p)                           // => 0.75
```

Row 0 of the matrix is the two true 0s (one right, one predicted 1); row 1 the four true 1s (one
predicted 0, three right). To fix the order, or include a class neither Array has, give `labels`:

```clay continue
(Learn confusionMatrix(y, p, #{labels: [1, 0]})) get("matrix")   // => [[3, 1], [1, 1]]
```

`Learn report` prints a table like scikit-learn's `classification_report`:

```clay
import("learn")
Learn report(["cat", "dog", "cat", "bird"], ["cat", "dog", "dog", "bird"]) print
```

```text
              precision  recall    f1  support
bird               1.00    1.00  1.00        1
cat                1.00    0.50  0.67        2
dog                0.50    1.00  0.67        1

accuracy                         0.75        4
macro avg          0.83    0.83  0.78        4
weighted avg       0.88    0.75  0.75        4
```

Support is how many true labels each class has. The macro average counts each class the same; the
weighted average counts each by its support.

### The positive class

Precision, recall and f1 on two classes are about one of them, the positive class. learn picks it
when it can: 1 when the labels are 0 and 1, `true` when they are booleans. Otherwise name it:

```clay
import("learn")
y = ["spam", "ham", "spam", "ham"]
p = ["spam", "spam", "spam", "ham"]
Learn precision(y, p, #{positive: "spam"})   // => 0.6666667
Learn recall(y, p, #{positive: "spam"})      // => 1
```

Without `positive` these raise an error saying which labels it found. The same `positive` option
goes to `rocCurve`, `rocAuc` and `logLoss`, and to `crossValidate` and `gridSearch`, which pass it
on.

### More than two classes

With more classes, precision, recall and f1 need `average`, which says how to combine the classes:

| `average` | |
|---|---|
| `"macro"` | the mean over the classes, each counting the same: a rare class matters as much as a common one |
| `"weighted"` | the mean weighted by each class's number of true labels |
| `"micro"` | count every prediction together (for single-label problems, the same as accuracy) |

```clay
import("learn")
y = ["a", "a", "a", "a", "b", "c"]
p = ["a", "a", "a", "a", "c", "c"]
Learn recall(y, p, #{average: "macro"})      // => 0.6666667
Learn recall(y, p, #{average: "weighted"})   // => 0.8333333
Learn recall(y, p, #{average: "micro"})      // => 0.8333333
```

Every `a` is found but the one `b` is missed: macro averaging shows that clearly, weighted
averaging less, as `a` has most of the rows.

### Probabilities: ROC and log loss

These score a model's probabilities, not its yes-or-no predictions.

| | |
|---|---|
| `Learn rocCurve(y, scores, opts)` | `#{fpr, tpr, thresholds, auc}`: for each threshold, the false-positive rate and true-positive rate of counting every row scoring at least that as positive |
| `Learn rocAuc(y, scores, opts)` | the area under the ROC curve: the chance a positive row scores above a negative one. 1 is perfect, 0.5 chance |
| `Learn logLoss(y, proba, opts)` | the mean of −log(the probability given to the true class): lower is better, and a confident wrong answer costs a lot |

`scores` are numbers, higher meaning more likely positive, or `predictProba`'s rows for two
classes, of which the second (the positive class's, when the classes are 0 and 1 or false and
true) is used.

```clay
import("learn")
y = [1, 0, 1, 1, 0, 1]
Learn rocAuc(y, [0.9, 0.2, 0.4, 0.8, 0.3, 0.7])   // => 1
Learn rocAuc(y, [0.9, 0.5, 0.4, 0.8, 0.3, 0.7])   // => 0.875
roc = Learn rocCurve(y, [0.9, 0.5, 0.4, 0.8, 0.3, 0.7])
roc get("fpr")                           // => [0, 0, 0, 0, 0.5, 0.5, 1]
roc get("tpr")                           // => [0, 0.25, 0.5, 0.75, 0.75, 1, 1]
roc get("thresholds")                    // => [nil, 0.9, 0.8, 0.7, 0.5, 0.4, 0.3]
```

In the second, the negative row scoring 0.5 is above the positive one scoring 0.4: one pair of the
eight is out of order, so the area is 7 / 8. `fpr` and `tpr` are ready to plot, for example with
[clay-plot](https://github.com/mseminatore/clay-plot)'s `Plot roc`.

`logLoss` takes `predictProba`'s rows, in the order of the model's `classes` (give
`#{classes: model classes}` if they aren't simply the labels in `y`, sorted), or for two classes
one probability per row, of the positive class:

```clay
import("learn")
round3 = { |v| Math round(v * 1000) / 1000.0 }
round3(Learn logLoss([1, 0, 1], [[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]]))   // => 0.228
round3(Learn logLoss([1, 0, 1], [0.9, 0.2, 0.7]))                         // => 0.228
round3(Learn logLoss([1, 0, 1], [0.1, 0.9, 0.3]))                         // => 1.936
```

## Regression

| | |
|---|---|
| `Learn mse(y, p)` | the mean squared error |
| `Learn rmse(y, p)` | its square root, in the targets' own units |
| `Learn mae(y, p)` | the mean absolute error: less swayed by a few large errors |
| `Learn r2(y, p)` | R², 1 − (squared error) / (squared spread of `y` about its mean): 1 is perfect, 0 no better than always predicting the mean, below 0 worse |

```clay
import("learn")
y = [3, 5, 7, 9]
p = [2, 5, 8, 9]
Learn mse(y, p)                          // => 0.5
Learn mae(y, p)                          // => 0.5
Learn r2(y, p)                           // => 0.9
Learn r2(y, [6, 6, 6, 6])                // => 0
```

## Clustering

`Learn silhouette(x, labels)` scores how well the rows fall into clusters, from the rows and
their cluster labels: the mean over the rows of `(b - a) / max(a, b)`, where `a` is a row's mean
distance to the other rows of its cluster and `b` its mean distance to the rows of the nearest
other cluster. 1 is tight, well-separated clusters, 0 clusters that overlap, below 0 rows in the
wrong ones. `Learn silhouetteSamples(x, labels)` gives each row's own. The labels can be any
values, and there must be 2 to n − 1 clusters.

```clay
import("learn")
x = [[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10]]
Math round(Learn silhouette(x, [0, 0, 0, 1, 1, 1]) * 100) / 100.0   // => 0.92
Math round(Learn silhouette(x, [0, 0, 1, 1, 1, 1]) * 100) / 100.0   // => 0.46
```

It is the usual way to [choose the number of clusters](clustering.md#choosing-k) for k-means.

## Which metric?

- **Accuracy** is the plainest, but misleads when one class is much more common: with 95% of
  rows negative, predicting "negative" always scores 0.95. Compare with a
  [baseline](models.md#baselines).
- **Precision and recall** matter when the two kinds of mistake cost differently: recall when
  missing a positive is worse (a disease), precision when a false alarm is (a spam filter
  binning real mail). F1 balances them.
- **ROC AUC** judges how well a model ranks the rows, whatever threshold is used later, and isn't
  fooled by uneven classes. It is a good default for comparing classifiers.
- **Log loss** judges the probabilities themselves: use it when they will be used as
  probabilities.
- For regression, **RMSE** and **MAE** are in the targets' units; **R²** is unitless, so it
  compares across problems.

In [`crossValidate` and `gridSearch`](model-selection.md#cross-validation), give the metric by
name: `"accuracy"`, `"precision"`, `"recall"`, `"f1"`, `"rocAuc"`, `"logLoss"`, `"mse"`, `"rmse"`,
`"mae"` or `"r2"`.
