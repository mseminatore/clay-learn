# Models

[← Back to the README](../README.md)

- [What every model has](#what-every-model-has)
- [k-nearest neighbours](#k-nearest-neighbours)
- [Linear and ridge regression](#linear-and-ridge-regression)
- [Logistic regression](#logistic-regression)
- [Baselines](#baselines)
- [ann networks](#ann-networks)
- [Your own model](#your-own-model)
- [Faster with learn-native](#faster-with-learn-native)

## What every model has

`Learn` makes every model, from a Dict of options (all optional). A model is trained with `fit`
and then used:

| Method | Gives |
|---|---|
| `fit(x, y)` | trains on the rows `x` and their labels (or targets) `y`, and returns the model, so `Learn knnClassifier fit(x, y) predict(rows)` works |
| `predict(x)` | an Array with a prediction for each row: a label, or for a regressor a number |
| `score(x, y)` | accuracy for a classifier, R² for a regressor |
| `classes` | a classifier's labels as seen in `fit`, sorted: numbers by value, strings byte by byte, `false` before `true` |
| `predictProba(x)` | a classifier's probabilities: a row for each row of `x`, one per class, in the order of `classes` |
| `isClassifier` | `true` for a classifier |

The rows are an Array of rows of numbers, all the same length (or a DataFrame or AnnData; see
[Preparing data](preparing-data.md#rows-and-labels)). Labels can be any values; models raise an
error that says what is wrong when the rows or labels don't fit.

| Made by | Model |
|---|---|
| `Learn knnClassifier(opts)` | the most common label among the `k` nearest training rows |
| `Learn knnRegressor(opts)` | the mean target of the `k` nearest training rows |
| `Learn linearRegression(opts)`, `Learn ridge(opts)` | a number from a weighted sum of the columns |
| `Learn logisticRegression(opts)` | a weight per column, and a probability for each class from their weighted sum |
| `Learn baseline(opts)` | a model that ignores the inputs: the score a real model must beat |
| `Learn kMeans(opts)` | k-means clustering: groups the rows into `k` clusters, with no labels; see [Clustering](clustering.md) |
| `Learn annClassifier(block, opts)` | a neural network from the [ann](https://github.com/mseminatore/clay-ann) brick |

## k-nearest neighbours

k-nearest neighbours keeps the training rows, and predicts each new row from the `k` training
rows nearest to it: the most common label among them (`knnClassifier`), or the mean of their
targets (`knnRegressor`). There is nothing to train, so `fit` is instant and the work is in
predicting.

```clay
import("learn")
x = [[1, 1], [1, 2], [2, 1], [8, 8], [8, 9], [9, 8], [5, 5]]
y = ["a", "a", "a", "b", "b", "b", "a"]

knn = Learn knnClassifier(#{k: 3}) fit(x, y)
knn predict([[0, 0], [9, 9], [5, 6]])    // => [a, b, b]
knn predictProba([[5, 6]])               // => [[0.33333334, 0.6666667]]
```

`[5, 6]` is nearest to `[5, 5]` (an `a`) but its next two neighbours are `b`s, so two thirds of
its neighbours vote `b`.

| Option | |
|---|---|
| `k` | how many neighbours (5) |
| `weights` | `"uniform"` (each neighbour counts the same, the default) or `"distance"` (each counts 1 / its distance, so nearer ones count more; a training row at distance 0 decides alone) |
| `metric` | `"euclidean"` (straight-line distance, the default) or `"manhattan"` (the sum of the differences in each column) |

```clay continue
near = Learn knnClassifier(#{k: 3, weights: "distance"}) fit(x, y)
near predict([[5, 6]])                   // => [a]
(knn neighbors([5, 6])) at(0)            // => [6, 3, 4]
knn neighbors([0, 0], 1)                 // => [[0], [1.4142135]]
```

Weighted by distance, `[5, 6]` goes the other way: its `a` neighbour is 1 away and counts 1,
while the two `b`s, about 3.6 and 4.2 away, count about 0.28 and 0.24. `neighbors(row, k)` gives
`[indices, distances]` of the nearest training rows, nearest first (`k` defaults to the model's);
on equal distances the earlier row comes first.

A regressor predicts numbers:

```clay continue
reg = Learn knnRegressor(#{k: 2}) fit([[0], [1], [2], [3]], [0, 10, 20, 30])
reg predict([[1.5], [0]])                // => [15, 5]
reg score([[1.5], [0.5]], [15, 5])       // => 1
```

Distances add up every column, so a column measured in thousands outweighs one measured in
units. Scale the columns first, with a scaler in a [pipeline](preparing-data.md#pipelines).

Each prediction compares the row with every training row, so in Clay k-NN suits up to some
thousands of training rows; [learn-native](#faster-with-learn-native) makes it about 20 times
faster.

## Linear and ridge regression

Linear regression predicts a number as a weighted sum of the columns plus an intercept, with the
weights that make the squared errors on the training rows as small as they can be. Here are ten
flats, with their floor area in m², rooms and age in years, and their prices in thousands:

```clay
import("learn")
x = [[50, 2, 30], [70, 3, 15], [65, 3, 40], [90, 4, 5], [120, 5, 20], [45, 1, 50], [80, 3, 10],
     [100, 4, 35], [60, 2, 8], [110, 4, 25]]
y = [150, 230, 190, 320, 380, 120, 270, 300, 210, 350]
round2 = { |v| Math round(v * 100) / 100.0 }

lr = Learn linearRegression fit(x, y)
(lr coef) map { |w| round2(w) }          // => [3.15, -0.99, -1.22]
round2(lr intercept)                     // => 35.37
(lr predict([[75, 3, 20]])) map { |p| round2(p) }   // => [244.13]
Math round((lr score(x, y)) * 1000) / 1000.0   // => 0.996
```

Each m² adds about 3.15 and each year takes off about 1.22, and the sum fits these prices
closely: `score` is R², 0.996. The rooms' weight is negative, yet
more rooms don't make a flat cheaper: rooms go with floor area, and once the area is counted, an
extra room in the same area counts for little either way. With columns that go together, the
weights split what they share in ways that ten rows can't pin down.

Ridge regression adds a penalty, `alpha` times the sum of the squared weights, which holds the
weights closer to 0: they come out steadier when columns go together or the rows are few, at the
cost of fitting the training rows a little less closely.

```clay continue
(Learn ridge(#{alpha: 100}) fit(x, y) coef) map { |w| round2(w) }   // => [3.05, 0.13, -1.18]
```

(Here on the columns as they are, to compare with the weights above.) The rooms' weight is now
small and positive, and the others hardly move.

| Option | |
|---|---|
| `alpha` | `ridge` only: the penalty (1.0). 0 is plain least squares; larger values hold the weights closer to 0 |
| `fitIntercept` | fit an intercept (`true`, the default), or make every prediction a weighted sum alone, through 0 |

| Method | Gives |
|---|---|
| `coef` | the weights, one per column |
| `intercept` | the prediction for a row of 0s |
| `rank` | how many columns the fit could tell apart: fewer than the columns when some are constant or combinations of others |

They fit what scikit-learn's `LinearRegression` and `Ridge` fit, with the intercept not
penalized. When columns are exact combinations of others (a total next to its parts), many
weights predict equally well; as scikit-learn does, the fit gives the smallest of them, and a
constant column gets 0:

```clay continue
both = Learn linearRegression fit(x map { |r| r + [(r at(1)) * 10] }, y)
both rank                                // => 3
(both coef) map { |w| round2(w) }        // => [3.15, -0.01, -1.22, -0.1]
```

The ridge penalty treats every weight the same, which is only fair when the columns are on the
same scale, so scale them first in a [pipeline](preparing-data.md#pipelines), and choose `alpha`
with a [grid search](model-selection.md#grid-search). (Plain linear regression doesn't need
scaling: its predictions are the same either way.) Fitting works on the columns standardized,
with a QR factorization, which keeps the digits that 32-bit floats can hold: about 30 ms for 442
rows of 10 columns.

## Logistic regression

Logistic regression learns a weight for each column and an intercept. For a row it adds up
each value times its weight, plus the intercept, and turns the sum into a probability with the
sigmoid (1 / (1 + e^-sum)): above 0 leans to the second class, below to the first. With more than
two classes it learns a row of weights per class and turns the sums into probabilities with a
softmax.

```clay
import("learn")
x = [[1, 2], [2, 1], [2, 3], [3, 3], [4, 2], [3, 5], [5, 4], [6, 5], [5, 6], [7, 7], [4, 4], [6, 3]]
y = ["no", "no", "no", "no", "yes", "no", "yes", "yes", "yes", "yes", "no", "yes"]
round2 = { |v| Math round(v * 100) / 100.0 }

lr = Learn logisticRegression fit(x, y)
lr predict([[1, 1], [7, 6]])             // => [no, yes]
((lr predictProba([[4, 3]])) at(0)) map { |p| round2(p) }   // => [0.49, 0.51]
(lr coef) map { |w| round2(w) }          // => [1.41, -0.08]
round2(lr intercept)                     // => -5.33
```

The first column pushes strongly towards `yes`; the second hardly matters. `decisionFunction(x)`
gives each row's sum before the sigmoid:

```clay continue
(lr decisionFunction([[1, 1], [7, 6]])) map { |z| round2(z) }   // => [-4, 4.04]
```

It fits what scikit-learn's `LogisticRegression` fits: the weights that minimize the log loss
plus an L2 penalty on the weights, `0.5 * (sum of the squared weights) + C * (sum of the rows'
log losses)`, with the intercept not penalized.

| Option | |
|---|---|
| `C` | how loosely to fit (1.0). A smaller `C` holds the weights closer to 0: a simpler model, less swayed by a few rows; a larger one fits the training rows more closely |
| `classWeight` | `nil` (every row counts the same) or `"balanced"`: each row counts n / (classes × its class's count), so a rare class counts as much in total as a common one. Use it when one class is much rarer and you care about finding it |
| `maxIter` | the most steps the fit may take (100) |
| `tol` | the fit stops when the slope of the loss is smaller than this in every direction and the next step would change no weight by more than this, relative to the weight (0.000001) |

```clay continue
(Learn logisticRegression(#{C: 0.1}) fit(x, y) coef) map { |w| round2(w) }   // => [0.46, 0.12]
```

| Method | Gives |
|---|---|
| `coef` | the weights: an Array, one per column, for two classes; a row of them per class for more |
| `intercept` | a number for two classes; one per class for more |
| `decisionFunction(x)` | each row's weighted sum (for more classes, a row of them per class) |
| `nIter`, `converged` | how many steps the fit took, and whether it reached the minimum (false only if it stopped at `maxIter`) |

Fitting is Newton's method: a handful of steps, about a quarter of a second for 768 rows of 8
columns, or a tenth of that with [learn-native](#faster-with-learn-native).
It works on the columns standardized, whatever their units, and gives the weights back in the
columns' own units, so unscaled columns fit accurately too. Still, scale the columns first, in
a [pipeline](preparing-data.md#pipelines): the penalty treats every weight the same, which is
only fair when the columns are on the same scale, and scaled weights can be compared with each
other. With more than two classes:

```clay
import("learn")
x = [[0, 0], [1, 0], [0, 1], [5, 0], [6, 1], [5, 1], [0, 5], [1, 6], [0, 6], [3, 3]]
y = ["red", "red", "red", "green", "green", "green", "blue", "blue", "blue", "red"]
m = Learn logisticRegression fit(x, y)
m classes                                // => [blue, green, red]
m predict([[6, 0], [0, 7], [1, 1]])      // => [green, blue, red]
(m coef) size                            // => 3
```

## Baselines

A baseline ignores the rows and predicts from the labels alone. It is the score a real model has
to beat: a model with 90% accuracy is no good if 90% of the rows have the same label.

| `strategy` | Predicts |
|---|---|
| `"mostFrequent"` | the most common training label, always (the default; on a tie, the first class) |
| `"stratified"` | labels drawn at random in the training proportions (`seed` makes them repeat) |
| `"mean"`, `"median"` | for numbers: the training targets' mean or median, always |

```clay
import("learn")
x = [[1], [2], [3], [4], [5]]
Learn baseline fit(x, ["a", "b", "b", "b", "a"]) predict([[9], [0]])   // => [b, b]
(Learn baseline fit(x, ["a", "b", "b", "b", "a"])) predictProba([[9]])   // => [[0.4, 0.6]]
Learn baseline(#{strategy: "median"}) fit(x, [1, 2, 10, 3, 4]) predict([[0]])   // => [3]
Learn baseline(#{strategy: "stratified", seed: 3}) fit(x, ["a", "b", "b", "b", "a"]) predict(x)   // => [a, a, b, b, b]
```

A classifier baseline's `predictProba` gives every row the training proportions, so its ROC AUC
is 0.5, which is chance.

## ann networks

`Learn annClassifier(block, opts)` makes a learn classifier from a block that builds a network
with the [ann](https://github.com/mseminatore/clay-ann) brick. The network can then be
cross-validated, grid-searched, put in a pipeline and scored next to any other model. learn
doesn't depend on ann: import ann in your program.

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

`fit` builds a new network from the block and trains it with `train`, so each fold of a
cross-validation trains its own. The labels can be anything:

- A network with one output learns two classes: the second, in sorted order, is 1.
- A network with an output per class learns one-hot rows of them.

`predictProba` turns the outputs into each class's probability. The option `seed` is passed to
`Ann seed` before each network is built, so training repeats exactly. `network` gives the trained
network, for ann's own methods (`save`, `exportC`, ...).

## Your own model

Pipelines, cross-validation, grid search and the metrics call only a model's methods, so any
object with the methods above can take part. The least it needs is `fit(x, y)`, returning
itself, and `predict(x)`. A classifier adds `classes`, and `predictProba` for the metrics that use
probabilities (ROC AUC and log loss).

Here is a nearest-centroid classifier: it remembers each class's mean row and predicts the class
whose mean is nearest.

```clay
import("learn")

Centroids = Object clone {
    _classes = nil
    _means = nil

    fit(x, y) {
        _classes = []
        _means = []
        y each { |label| (_classes contains(label)) ifFalse { _classes append(label) } }
        _classes = _classes sort
        _classes each { |c|
            rows = []
            x size times { |i| (y at(i) == c) ifTrue { rows append(x at(i)) } }
            _means append((0..((x at(0)) size - 1)) map { |j|
                (rows reduce(0.0) { |s, r| s + r at(j) }) / rows size
            })
        }
        self
    }
    classes() { _classes }
    predict(x) {
        x map { |r|
            best = 0
            bestD = nil
            _means size times { |c|
                m = _means at(c)
                d = 0.0
                r size times { |j| d = d + (r at(j) - m at(j)) * (r at(j) - m at(j)) }
                ((bestD == nil) || (d < bestD)) ifTrue {
                    best = c
                    bestD = d
                }
            }
            _classes at(best)
        }
    }
}

x = [[1, 1], [1, 2], [2, 1], [8, 8], [8, 9], [9, 8], [2, 2], [9, 9]]
y = ["a", "a", "a", "b", "b", "b", "a", "b"]
Centroids clone fit(x, y) predict([[0, 0], [7, 9]])   // => [a, b]
cv = Learn crossValidate({ Centroids clone }, x, y, #{k: 4, seed: 1})
cv get("mean")                           // => 1
```

`crossValidate` treats a model as a classifier when it has `classes` (or `isClassifier` returns
true), and then stratifies the folds and scores accuracy by default. A transform step for a
pipeline is the same idea, with `fit(x)` and `transform(x)`: see
[your own step](preparing-data.md#your-own-step).

## Faster with learn-native

The [learn-native](https://github.com/mseminatore/clay-learn-native) brick is a C kernel for the
heavy loops of learn's parts: the distances of k-nearest neighbours, of the
[k-NN imputer](preparing-data.md#filling-in-missing-values), of [k-means](clustering.md) and of
the [silhouette score](metrics.md#clustering), and the sums over the rows that fitting logistic
regression repeats at each step. Import it next to learn and they use it by
themselves, with the same results, to the last bit:

| | learn alone | with learn-native |
|---|---|---|
| k-NN predictions for 154 rows (614 training rows, 8 columns) | 307 ms | 13 ms |
| k-NN imputer, fit and fill 768 rows | 970 ms | 205 ms |
| logistic regression, fit 768 rows of 8 columns | 220 ms | 21 ms |
| logistic regression, 5-fold cross-validation in a pipeline | 890 ms | 220 ms |
| k-means, 8 clusters, 10 starts, 768 rows | 6.9 s | 94 ms |
| silhouette score of 768 rows | 1.2 s | 22 ms |

Around the kernel the rest stays in Clay (checking the rows, scaling, scoring), which is why
cross-validation gains less than a single fit. It is a native brick, compiled with your C
compiler the first time it is imported, which is why it is separate: learn itself needs no
compiler. Logistic regression needs learn-native 0.2.0 or later, and k-means and the silhouette
0.3.0 or later; with an older one, they run in Clay and the rest still uses the kernel.

```clay norun
import("learn")
import("learn-native")
Learn native                 // true: the kernel is in use
```

`Learn native` says whether the kernel is in use; `Learn useNative(false)` goes back to the Clay
code (to compare, or to time the two) and `Learn useNative(true)` to the kernel, if it is there.
Install it with `clay bricks add github.com/mseminatore/clay-learn-native learn-native`; it needs
Clay 0.3.18 or later.
