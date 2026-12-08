# Choosing a model

[← Back to the README](../README.md)

- [Train and test sets](#train-and-test-sets)
- [Folds](#folds)
- [Cross-validation](#cross-validation)
- [Grid search](#grid-search)
- [Keeping the test rows out](#keeping-the-test-rows-out)

A model's score on the rows it was trained on says little: k-NN with `k: 1` gets every training
row right by remembering it. What matters is how it does on rows it hasn't seen, and that is what
these measure. Anything random takes a `seed`, so results repeat; without one, each run differs.

## Train and test sets

`Learn split(x, y, opts)` holds out some rows as a test set and gives
`[xTrain, xTest, yTrain, yTest]`:

```clay
import("learn")
x = (0..9) map { |i| [i] }
y = ["a", "a", "a", "a", "a", "a", "b", "b", "b", "b"]

[xTrain, xTest, yTrain, yTest] = Learn split(x, y, #{test: 0.2, seed: 1})
xTest size                               // => 2
[xTrain, xTest, yTrain, yTest] = Learn split(x, y, #{test: 3, shuffle: false})
xTest                                    // => [[7], [8], [9]]
```

| Option | |
|---|---|
| `test` | the share of rows held out (0.2), or a number of rows |
| `seed` | makes the shuffle repeat |
| `stratify` | `true` keeps each class's share the same on both sides: with few rows or a rare class, a plain shuffle can leave the test set with too few (or none) of a class |
| `shuffle` | `false` holds out the last rows, in order: for data in time order, where the test rows should come after the training ones |

```clay continue
[xTrain, xTest, yTrain, yTest] = Learn split(x, y, #{test: 0.5, seed: 1, stratify: true})
yTest sort                               // => [a, a, a, b, b]
```

Without `y`, it splits only the rows: `[xTrain, xTest] = Learn split(x, nil, #{seed: 1})`.

## Folds

One test set gives one score, which depends on which rows happened to land in it. k-fold splits
the rows into `k` folds; each fold is the test set once, with the other folds as its training
rows. `Learn kFold(n, opts)` gives each fold's `[trainIndices, testIndices]` for `n` rows (or for
an Array of rows):

```clay
import("learn")
folds = Learn kFold(6, #{k: 3, shuffle: false})
folds size                               // => 3
folds at(0)                              // => [[2, 3, 4, 5], [0, 1]]
(Learn kFold(6, #{k: 3, seed: 1})) at(0)   // => [[0, 1, 3, 5], [2, 4]]
```

`Learn stratifiedKFold(y, opts)` makes folds that each keep about the classes' shares, from the
labels:

```clay continue
y = ["a", "a", "a", "a", "b", "b"]
(Learn stratifiedKFold(y, #{k: 2, seed: 1})) map { |f| (f at(1)) map { |i| y at(i) } }   // => [[a, a, b], [a, a, b]]
```

Both take `k` (5), `seed` and `shuffle` (true). You rarely need them directly:
`crossValidate` and `gridSearch` make the folds for you.

## Cross-validation

`Learn crossValidate(block, x, y, opts)` fits a new model on each fold's training rows and scores
it on the fold's test rows. The block makes the model; it is called once per fold, so each fold
starts fresh.

```clay
import("learn")
x = [[1, 1], [1, 2], [2, 1], [2, 2], [8, 8], [8, 9], [9, 8], [9, 9], [5, 4], [4, 5]]
y = ["small", "small", "small", "small", "large", "large", "large", "large", "small", "small"]

cv = Learn crossValidate({ Learn knnClassifier(#{k: 3}) }, x, y, #{k: 5, seed: 1})
cv get("metric")                         // => accuracy
cv get("scores")                         // => [1, 1, 1, 1, 1]
cv get("mean")                           // => 1
cv get("std")                            // => 0
cv get("lowerIsBetter")                  // => false
```

The result has the metric's name, each fold's score, their mean and standard deviation, and
whether a lower score is better (true for the error metrics).

| Option | |
|---|---|
| `k` | the number of folds (5) |
| `seed`, `shuffle` | as for the folds |
| `stratify` | stratified folds: on by default for classifiers |
| `metric` | a metric's name, an Array of them, or a block (below). Classifiers default to `"accuracy"`, regressors to `"r2"` |
| `positive`, `average` | passed on to the metrics: see [the positive class](metrics.md#the-positive-class) |

The metric names are `"accuracy"`, `"precision"`, `"recall"`, `"f1"`, `"rocAuc"` and `"logLoss"`
for classifiers (the last two use `predictProba`), and `"mse"`, `"rmse"`, `"mae"` and `"r2"` for
regressors. With an Array of them, each is scored on the same folds, and the result is a Dict of
each one's result:

```clay continue
both = Learn crossValidate({ Learn knnClassifier(#{k: 3}) }, x, y,
                           #{k: 5, seed: 1, metric: ["accuracy", "f1"], positive: "large"})
both keys sort                           // => [accuracy, f1]
(both get("f1")) get("scores")           // => [1, 1, 1, 1, 0]
```

One fold's test rows have no `large` row, so there is nothing to find and its f1 is 0.

A block metric is given the fitted model and the fold's test rows and labels, and returns a
number, for anything the named metrics don't cover:

```clay continue
smallRecall = { |model, xt, yt| Learn recall(yt, model predict(xt), #{positive: "small"}) }
(Learn crossValidate({ Learn knnClassifier(#{k: 3}) }, x, y, #{k: 5, seed: 1, metric: smallRecall})) get("mean")   // => 1
```

## Grid search

Most models have settings to choose: k-NN's `k`, logistic regression's `C`. A grid search
cross-validates every combination of the values you list, all on the same folds, so the
comparison is fair, and picks the best. The block is given each combination as a Dict of options:

```clay continue
gs = Learn gridSearch({ |p| Learn knnClassifier(p) },
                      #{k: [1, 3, 5], weights: ["uniform", "distance"]}, x, y, #{k: 5, seed: 1})
gs get("best")                           // => {k: 1, weights: uniform}
gs get("bestScore")                      // => 1
(gs get("results")) size                 // => 6
((gs get("results")) at(0)) keys sort    // => [mean, params, scores, std]
(gs get("bestModel")) predict([[9, 7]])  // => [large]
```

`results` has each combination's `params`, `mean`, `std` and `scores`, in the order of the grid
(the first key's values change slowest). `best` is the combination with the best mean (the first
of equal ones), and `bestModel` is it fitted on all the rows; `refit: false` skips that.
`gridSearch` takes `crossValidate`'s options, with one metric; for the error metrics (`"mse"`,
`"rmse"`, `"mae"`, `"logLoss"`) the smallest wins.

Grid-search a pipeline by making the pipeline in the block:

```clay norun
gs = Learn gridSearch({ |p| Learn pipeline([Learn standardScaler, Learn logisticRegression(p)]) },
                      #{C: [0.01, 0.1, 1, 10]}, x, y, #{metric: "rocAuc"})
```

## Keeping the test rows out

A score means something only if nothing about the rows it was measured on went into the model.
Three ways that happens by accident:

- **Preparing all the rows before splitting.** A scaler or imputer fitted on all the rows has
  learned from the test rows. Put them in a [pipeline](preparing-data.md#pipelines) instead, so
  each fold fits them on its own training rows.
- **Choosing settings on the test set.** Trying settings until the test score is good tunes the
  model to those test rows. Grid-search with cross-validation on the training rows instead.
- **Reporting the grid search's best score.** It was the best of several on the same folds, so it
  is a little optimistic. For a fair final number, hold out a test set first, grid-search on the
  rest, and score `bestModel` once on the test set:

```clay norun
[xTrain, xTest, yTrain, yTest] = Learn split(x, y, #{test: 0.25, seed: 1, stratify: true})
gs = Learn gridSearch(build, grid, xTrain, yTrain, #{seed: 1, metric: "rocAuc"})
Learn rocAuc(yTest, (gs get("bestModel")) predictProba(xTest))   // the number to report
```
