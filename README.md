# learn

Machine learning for [Clay](https://github.com/mseminatore/clay) beyond neural networks:
k-nearest neighbours, logistic regression, baselines, scaling and imputing, pipelines, metrics, train/test splits,
cross-validation and grid search. Networks from the [ann](https://github.com/mseminatore/clay-ann)
brick work as models too, so every model is tested and scored the same way. Needs Clay 0.3.17 or
later.

```clay
import("learn")

// two measurements per sample, and what kind each is
x = [[1, 1], [1, 2], [2, 1], [2, 2], [8, 8], [8, 9], [9, 8], [9, 9], [5, 4], [4, 5]]
y = ["small", "small", "small", "small", "large", "large", "large", "large", "small", "small"]

[xTrain, xTest, yTrain, yTest] = Learn split(x, y, #{test: 0.3, seed: 2, stratify: true})
knn = Learn knnClassifier(#{k: 3}) fit(xTrain, yTrain)
knn predict([[0, 1], [7, 9]])            // => [small, large]
Learn accuracy(yTest, knn predict(xTest))   // => 1
```

Everything is made by `Learn`. Data are Arrays of rows of numbers, one row per sample; a DataFrame
(from the dataframe brick) or an AnnData works too. Labels are an Array of any values: numbers,
strings or booleans. Anything random takes a `seed`, so results repeat.

- [Models](#models)
- [Preparing rows](#preparing-rows)
- [Metrics](#metrics)
- [Choosing a model](#choosing-a-model)
- [ann networks](#ann-networks)
- [Faster with learn-native](#faster-with-learn-native)
- [Install](#install)

## Models

Every model has `fit(x, y)`, which returns the model; `predict(x)`, an Array of predictions; and
`score(x, y)`, accuracy for a classifier and R² for a regressor. Classifiers also have
`predictProba(x)`, each row's probability for each class, in the order of `classes`.

| Made by | Model |
|---------|-------|
| `Learn knnClassifier(opts)` | the most common label among the `k` nearest training rows |
| `Learn knnRegressor(opts)` | the mean target of the `k` nearest training rows |
| `Learn logisticRegression(opts)` | a weight per feature, and a probability for each class from their weighted sum |
| `Learn baseline(opts)` | a model that ignores the inputs: the score a real model must beat |
| `Learn annClassifier(block, opts)` | an ann network ([below](#ann-networks)) |

k-nearest neighbours options: `k` (5); `weights`, `"uniform"` or `"distance"` (each neighbour counts
1 / its distance, and training rows at distance 0 decide alone); `metric`, `"euclidean"` or
`"manhattan"`. `neighbors(row, k)` gives the nearest training rows' `[indices, distances]`. The
search compares every training row, so in Clay it suits up to some thousands of rows; with
[learn-native](#faster-with-learn-native) it is 20 times faster. Distances add up every
column, so scale the columns first: put a `standardScaler` before it in a [pipeline](#preparing-rows).

```clay continue
knn classes                              // => [large, small]
(knn predictProba([[1, 1]])) at(0)       // => [0, 1]
(knn neighbors([0, 0], 2)) at(0)         // => [0, 2]
```

`baseline` strategies: `"mostFrequent"` (the default: always the most common training label),
`"stratified"` (labels drawn at random in the training proportions, with `seed`), and for numbers
`"mean"` and `"median"`. A classifier baseline's `predictProba` gives every row the training
proportions, so its ROC AUC is 0.5.

```clay continue
(Learn baseline fit(xTrain, yTrain)) score(xTest, yTest)   // => 0.6666667
```

Logistic regression fits a weight to each feature and an intercept, and turns their weighted sum
into a probability: a sigmoid for two classes, a softmax over a row of weights per class for more.
It minimizes the log loss plus an L2 penalty on the weights, as scikit-learn's `LogisticRegression`
does, and gives the same weights. Options: `C` (1.0), how loosely to fit: a smaller `C` keeps the
weights smaller; `classWeight: "balanced"`, to count each class as much as the others however many
rows it has; `maxIter` (100) and `tol` (0.000001) for the fit, which is Newton's method and takes a
few steps. `coef` gives the weights (a row per class for more than two), `intercept` the
intercept, `decisionFunction(x)` each row's weighted sum (above 0 means the second class), and
`converged` whether the fit reached the minimum. Scale the columns first: the penalty treats
every weight the same, so it should see them on the same scale.

```clay continue
lr = Learn logisticRegression fit(xTrain, yTrain)
lr predict([[0, 1], [7, 9]])             // => [small, large]
lr coef size                             // => 2
((lr predictProba([[5, 5]])) at(0)) map { |p| Math round(p * 100) / 100.0 }   // => [0.25, 0.75]
lr score(xTest, yTest)                   // => 1
```

## Preparing rows

| Made by | |
|---------|---|
| `Learn standardScaler` | each column to mean 0 and standard deviation 1, with the training rows' mean and std (`means`, `stds`) |
| `Learn minMaxScaler` | each column to 0..1 over the training rows' range (`mins`, `maxs`) |
| `Learn knnImputer(opts)` | each `nil` filled from the `k` (5) nearest training rows that have a value there |
| `Learn pipeline(steps)` | steps with `fit` and `transform`, then a model, used as one model |

Each has `fit(x)`, `transform(x)` and `fitTransform(x)`. Fit on the training rows, then transform
both the training and the test rows, so nothing about the test rows leaks into the model. A column
with no spread is only shifted, and `nil` stays `nil`.

The imputer measures distance over the columns two rows both have, each scaled to mean 0 and std 1,
as scikit-learn's `KNNImputer` does; with `weights: "distance"` nearer rows count more. Given a
DataFrame it fills the numeric columns, or those in `cols`, and gives back a DataFrame.

A pipeline fits each step on the rows the steps before it give, then fits the model. In
cross-validation it learns its scaling (or imputing) from each fold's training rows alone:

```clay
import("learn")
x = [[1, 100], [2, 300], [3, 200], [10, 900], [11, 700], [12, 800]]
y = [0, 0, 0, 1, 1, 1]
model = Learn pipeline([Learn standardScaler, Learn knnClassifier(#{k: 3})]) fit(x, y)
model predict([[2, 800], [11, 200]])     // => [0, 1]

imp = Learn knnImputer(#{k: 2}) fit([[1, 10], [2, 20], [3, 30], [nil, 40]])
imp transform([[2.5, nil], [nil, 35]])   // => [[2.5, 25], [2.5, 35]]
```

## Metrics

Each takes the true values and the predictions as Arrays, from any model.

| | |
|---|---|
| `Learn accuracy(y, p)` | the fraction predicted right |
| `Learn confusionMatrix(y, p, opts)` | `#{labels, matrix}`: `matrix at(a) at(b)` counts true `labels at(a)` predicted as `labels at(b)`; `opts` may give the `labels` |
| `Learn precision(y, p, opts)`, `recall`, `f1` | for the positive class of two, or averaged over more |
| `Learn report(y, p)` | each class's precision, recall, f1 and support, then accuracy and the averages, as text |
| `Learn rocCurve(y, scores, opts)` | `#{fpr, tpr, thresholds, auc}` |
| `Learn rocAuc(y, scores, opts)` | the area under the ROC curve: the chance a positive row scores above a negative one |
| `Learn logLoss(y, proba, opts)` | the mean of -log(the probability given to the true class) |
| `Learn mse(y, p)`, `rmse`, `mae`, `r2` | regression errors, and R² (1 is perfect, 0 no better than the mean) |

The positive class is 1 when the labels are 0 and 1, `true` for booleans, and otherwise is given
with `#{positive: "yes"}`. With more than two classes, precision, recall and f1 take
`#{average: "macro"}` (each class counts the same), `"weighted"` (by its number of true labels)
or `"micro"` (each prediction counts the same). `scores` for the ROC are numbers, higher meaning
more likely positive, or `predictProba`'s rows of two (the second is used).

```clay
import("learn")
y = [1, 0, 1, 1, 0, 1]
p = [1, 0, 0, 1, 1, 1]
Learn accuracy(y, p)                     // => 0.6666667
Learn precision(y, p)                    // => 0.75
Learn recall(y, p)                       // => 0.75
(Learn confusionMatrix(y, p)) get("matrix")   // => [[1, 1], [1, 3]]
Learn rocAuc(y, [0.9, 0.2, 0.4, 0.8, 0.3, 0.7])   // => 1
Learn report(["cat", "dog", "cat"], ["cat", "dog", "dog"]) print
```

```text
              precision  recall    f1  support
cat                1.00    0.50  0.67        2
dog                0.50    1.00  0.67        1

accuracy                         0.67        3
macro avg          0.75    0.75  0.67        3
weighted avg       0.83    0.67  0.67        3
```

## Choosing a model

| | |
|---|---|
| `Learn split(x, y, opts)` | `[xTrain, xTest, yTrain, yTest]`; `test`: the fraction (0.2) or number of rows held out; `stratify: true` keeps each class's share; `shuffle: false` holds out the last rows |
| `Learn kFold(n, opts)` | `[[trainIndices, testIndices], ...]` for `k` (5) folds of `n` rows |
| `Learn stratifiedKFold(y, opts)` | the same, with each class's share about equal in every fold |
| `Learn crossValidate(block, x, y, opts)` | a new model from `block` fitted on each fold's training rows and scored on its test rows: `#{metric, scores, mean, std, lowerIsBetter}` |
| `Learn gridSearch(block, grid, x, y, opts)` | `crossValidate` for every combination of the options in `grid`: `#{best, bestScore, bestModel, results}` |

`crossValidate` and `gridSearch` take `k`, `seed`, `shuffle`, `stratify` (on by default for
classifiers), and `metric`: `"accuracy"` (classifiers' default), `"precision"`, `"recall"`, `"f1"`,
`"rocAuc"`, `"logLoss"`, `"mse"`, `"rmse"`, `"mae"`, `"r2"` (regressors' default), or a block given
`(model, xTest, yTest)`. `crossValidate` also takes an Array of metrics, and then gives a Dict of
each one's result. `positive` and `average` are passed on to the metrics. A grid search tries every
combination on the same folds; `bestModel` is the best one fitted on all the rows (`refit: false`
skips it), and the error metrics count the smallest as best.

```clay
import("learn")
x = [[1, 1], [1, 2], [2, 1], [2, 2], [8, 8], [8, 9], [9, 8], [9, 9], [5, 4], [4, 5]]
y = ["small", "small", "small", "small", "large", "large", "large", "large", "small", "small"]

cv = Learn crossValidate({ Learn knnClassifier(#{k: 3}) }, x, y, #{k: 5, seed: 1})
cv get("mean")                           // => 1

gs = Learn gridSearch({ |p| Learn knnClassifier(p) }, #{k: [1, 3, 5], weights: ["uniform", "distance"]}, x, y, #{k: 5, seed: 1})
gs get("best")                           // => {k: 1, weights: uniform}
(gs get("results")) size                 // => 6
```

## ann networks

`Learn annClassifier(block, opts)` makes a learn classifier from a block that builds an ann
network, so a network can be cross-validated, grid-searched, put in a pipeline and scored next to
any other model. learn doesn't depend on ann: import it in your program.

```clay norun
import("ann")
import("learn")

network = {
    n = Ann network(#{"loss": "cross_entropy", "epochs": 200, "quiet": true})
    n input(8)
    n dense(16, "relu")
    n output(1, "sigmoid")
    n
}
build = { Learn pipeline([Learn standardScaler, Learn annClassifier(network, #{seed: 42})]) }
Learn crossValidate(build, x, y, #{metric: ["accuracy", "rocAuc"]})
```

`fit` builds a new network from the block and trains it with `train`. The labels can be anything:
a network with one output learns two classes (the second, in sorted order, as 1), and one with an
output per class learns one-hot rows. `predictProba` turns the outputs into each class's
probability. `seed` is passed to `Ann seed` before each network is built, so training repeats.
`network` gives the trained network, for ann's own methods (`save`, `exportC`, ...).

## Faster with learn-native

The [learn-native](https://github.com/mseminatore/clay-learn-native) brick is a C kernel for the
distance work of k-nearest neighbours and the k-NN imputer. Import it next to learn and both use
it by themselves: the same results, to the last bit, about 20 times faster for k-NN and 5 times for
the imputer. It is a native brick, compiled with your C compiler the first time it is imported,
which is why it is separate: learn itself needs no compiler.

```clay norun
import("learn")
import("learn-native")
Learn native                 // true: k-NN and the imputer search in C
```

`Learn native` says whether the kernel is in use; `Learn useNative(false)` goes back to the Clay
code (to compare, or to time the two) and `Learn useNative(true)` to the kernel, if it is there.

## Install

```sh
clay bricks add github.com/mseminatore/clay-learn learn
```

then `import("learn")`.

## Develop

```sh
clay tests/test_learn.clay     # the brick's tests
clay tests/test_docs.clay      # every example in README.md runs and gives what it shows
```

`.github/workflows/test.yml` runs both on Linux, macOS and Windows for every push and pull request.
