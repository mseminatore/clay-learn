# A worked example

[← Back to the README](../README.md)

This guide works through a small problem from start to finish: predicting whether a student
passes an exam from how many hours they studied and their score on a practice test. Along the
way it uses most of learn: a train/test split, a baseline, k-nearest neighbours, scaling and
pipelines, logistic regression, the metrics, cross-validation and a grid search. Every example
runs as shown; each `// =>` comment is what the line before it gives.

- [The data](#the-data)
- [Hold out a test set](#hold-out-a-test-set)
- [Start with a baseline](#start-with-a-baseline)
- [k-nearest neighbours](#k-nearest-neighbours)
- [Scale the columns, in a pipeline](#scale-the-columns-in-a-pipeline)
- [Logistic regression](#logistic-regression)
- [Reading the results](#reading-the-results)
- [Cross-validation](#cross-validation)
- [Choosing settings with a grid search](#choosing-settings-with-a-grid-search)
- [Where next](#where-next)

## The data

learn takes its data as an Array of rows, one row per sample, each row an Array of numbers. The
labels are a separate Array, one per row, of any values. Here each row is a student's hours of
study and practice-test score (out of 100), and the label is whether they passed:

```clay
import("learn")

x = [
    [4.2, 52], [9.3, 89], [2.7, 25], [0.6, 53], [3.1, 46], [7.2, 69], [7.8, 64], [5.4, 78],
    [3.1, 67], [9.2, 87], [9.3, 76], [4.4, 20], [4.1, 59], [6.1, 59], [7.1, 62], [6.2, 66],
    [4.3, 69], [4.4, 56], [6.5, 54], [9.2, 61], [0.5, 42], [0.9, 54], [7.6, 73], [4.6, 60],
    [7.8, 60], [5.4, 39], [4.6, 67], [9.5, 81], [3.7, 24], [6.5, 51], [5.4, 71], [1.1, 54],
    [1.7, 33], [8.2, 99], [5.2, 75], [6.8, 76], [4.5, 51], [8.5, 50], [8.5, 80], [4.3, 77]
]
y = [
    false, true, false, false, false, true, true, true, false, false,
    true, false, false, true, true, true, false, false, false, true,
    false, false, true, true, true, false, true, true, false, true,
    false, false, false, true, true, true, false, true, true, false
]

x size                                   // => 40
(y filter { |passed| passed }) size      // => 20
```

The labels are booleans, so the metrics know without being told that `true` (passed) is the
positive class. With labels like `"pass"` and `"fail"` you would name it: `#{positive: "pass"}`.
A [DataFrame](https://github.com/mseminatore/clay-dataframe) works in place of the rows too; see
[Preparing data](preparing-data.md#rows-and-labels).

## Hold out a test set

A model has to be judged on rows it didn't learn from, or it can score well by remembering
them. `Learn split` holds out a share of the rows (here a quarter) as a test set. `stratify: true`
keeps the share of passes the same on both sides, and `seed` makes the split repeat exactly; leave
it out and each run splits differently.

```clay continue
[xTrain, xTest, yTrain, yTest] = Learn split(x, y, #{test: 0.25, seed: 4, stratify: true})
xTrain size                              // => 30
xTest size                               // => 10
```

## Start with a baseline

Before any real model, see what you get from knowing nothing about the students. `Learn baseline`
ignores the inputs and always predicts the most common training label. Any model worth using
has to beat it.

```clay continue
base = Learn baseline fit(xTrain, yTrain)
base predict([[5, 60], [9, 95]])         // => [false, false]
base score(xTest, yTest)                 // => 0.5
```

`score` is accuracy, the fraction of the test rows predicted right. Half the students passed, so
any one answer for everyone is right half the time. (On a tie the baseline picks the first class
in sorted order, `false`.)

## k-nearest neighbours

k-nearest neighbours predicts a row's label from the `k` training rows nearest to it: the most
common label among them. Every model is made by `Learn`, trained with `fit(x, y)` (which
returns the model), and used with `predict(x)`:

```clay continue
knn = Learn knnClassifier(#{k: 5}) fit(xTrain, yTrain)
knn predict([[9, 95], [1, 30]])          // => [true, false]
knn score(xTest, yTest)                  // => 0.7
```

`predictProba` gives each class's probability, in the order of `classes`: for k-NN, the share of
the neighbours in each class. `neighbors` shows which training rows those were and how far away.

```clay continue
knn classes                              // => [false, true]
knn predictProba([[5, 60]])              // => [[0.2, 0.8]]
(knn neighbors([5, 60])) at(0)           // => [26, 18, 5, 25, 14]
```

There is a catch in the distances, though. A step of 1 in hours studied counts the same as a
step of 1 point on the practice test, and the scores spread over 80 points while the hours spread
over 10, so the score decides almost alone which students are nearest.

## Scale the columns, in a pipeline

A scaler puts the columns on the same footing. `Learn standardScaler` learns each column's mean
and standard deviation from the rows it is fitted on, and `transform` turns each value into how
many standard deviations it is from the mean:

```clay continue
round2 = { |v| Math round(v * 100) / 100.0 }
sc = Learn standardScaler fit(xTrain)
(sc means) map { |m| round2(m) }         // => [5.53, 60.8]
(sc stds) map { |s| round2(s) }          // => [2.84, 18.53]
((sc transform([[5, 60]])) at(0)) map { |v| round2(v) }   // => [-0.19, -0.04]
```

The scaler must learn from the training rows only, then be applied to the test rows as it is:
learning anything from the test rows would leak them into the model. A pipeline does this for
you. It fits each step on the training rows, passes the rows on, and then fits the model; when
it predicts, the new rows go through the same steps.

```clay continue
scaled = Learn pipeline([Learn standardScaler, Learn knnClassifier(#{k: 5})]) fit(xTrain, yTrain)
scaled score(xTest, yTest)               // => 0.7
```

With 10 test students each one is worth 10 points of accuracy, so one split can't tell these
models apart well. [Cross-validation](#cross-validation), below, measures them on every student.

## Logistic regression

Logistic regression learns a weight for each column and an intercept, adds them up for a row,
and turns the sum into a probability of passing. It is quick to fit, gives well-calibrated
probabilities, and its weights say how each column pushes the prediction.

```clay continue
lr = Learn pipeline([Learn standardScaler, Learn logisticRegression]) fit(xTrain, yTrain)
lr score(xTest, yTest)                   // => 0.7
((lr predictProba([[5, 60]])) at(0)) map { |p| round2(p) }   // => [0.59, 0.41]
```

The fitted model is the pipeline's last step, `model`. Since the columns were standardized, each
weight is the change in the log-odds of passing for one standard deviation more of that column:

```clay continue
(lr model coef) map { |w| round2(w) }    // => [1.53, 0.61]
round2(lr model intercept)               // => -0.04
```

Both weights are positive (more study and a better practice score both help), and an hour of
study, scaled, matters more than the practice test. The option `C` (1.0 by default) sets how
strongly the weights are held back; see [Models](models.md#logistic-regression).

## Reading the results

Accuracy is one number. The confusion matrix shows where the mistakes are: row `a`, column `b`
counts the students who truly had label `labels at(a)` and were predicted `labels at(b)`.

```clay continue
pred = lr predict(xTest)
(Learn confusionMatrix(yTest, pred)) get("labels")   // => [false, true]
(Learn confusionMatrix(yTest, pred)) get("matrix")   // => [[3, 2], [1, 4]]
Learn precision(yTest, pred)             // => 0.6666667
Learn recall(yTest, pred)                // => 0.8
```

Precision is the share of predicted passes that passed; recall, the share of real passes that
were predicted. `Learn report` puts them together for each class:

```clay continue
Learn report(yTest, pred) print
```

```text
              precision  recall    f1  support
false              0.75    0.60  0.67        5
true               0.67    0.80  0.73        5

accuracy                         0.70       10
macro avg          0.71    0.70  0.70       10
weighted avg       0.71    0.70  0.70       10
```

Support is how many test students truly had each label. The averages combine the two classes:
macro counts each class the same, weighted by its support.

ROC AUC looks at the probabilities rather than the yes/no predictions: it is the chance that a
student who passed gets a higher probability than one who failed. 1 is perfect, 0.5 no better
than chance.

```clay continue
round2(Learn rocAuc(yTest, lr predictProba(xTest)))   // => 0.84
```

## Cross-validation

A single test set of 10 students gives a rough answer. Cross-validation splits the rows into `k`
folds, and for each fold trains a new model on the other folds and scores it on that one, so
every student is tested once. The mean of the folds' scores is a steadier estimate, and their
standard deviation shows how much it varies.

`Learn crossValidate` takes a block that makes a new, unfitted model (it is called once per
fold), the rows, the labels, and options. With a pipeline, each fold learns its scaling from its
own training rows.

```clay continue
cv = Learn crossValidate({ Learn pipeline([Learn standardScaler, Learn logisticRegression]) },
                         x, y, #{k: 5, seed: 1})
cv get("metric")                         // => accuracy
(cv get("scores")) size                  // => 5
round2(cv get("mean"))                   // => 0.88
```

Given an Array of metrics, it scores each and gives a Dict of the results. Here are the four
models so far, all on the same folds:

```clay continue
compare = { |make|
    r = Learn crossValidate(make, x, y, #{k: 5, seed: 1, metric: ["accuracy", "rocAuc"]})
    [round2((r get("accuracy")) get("mean")), round2((r get("rocAuc")) get("mean"))]
}
compare({ Learn baseline })              // => [0.5, 0.5]
compare({ Learn knnClassifier(#{k: 5}) })   // => [0.78, 0.83]
compare({ Learn pipeline([Learn standardScaler, Learn knnClassifier(#{k: 5})]) })   // => [0.83, 0.9]
compare({ Learn pipeline([Learn standardScaler, Learn logisticRegression]) })      // => [0.88, 0.93]
```

The baseline's ROC AUC is 0.5, as it gives every student the same probability. Scaling makes a
clear difference to k-NN, and logistic regression does best: both columns push the same way, so
a weighted sum of them suits this problem.

## Choosing settings with a grid search

How many neighbours should k-NN use, and should nearer ones count more? `Learn gridSearch`
cross-validates every combination of the values you give, all on the same folds, and picks the
best. The block now takes the combination, a Dict of options, to make each model.

```clay continue
gs = Learn gridSearch({ |p| Learn pipeline([Learn standardScaler, Learn knnClassifier(p)]) },
                      #{k: [3, 5, 9, 15], weights: ["uniform", "distance"]},
                      x, y, #{k: 5, seed: 1, metric: "rocAuc"})
(gs get("results")) size                 // => 8
gs get("best")                           // => {k: 9, weights: uniform}
round2(gs get("bestScore"))              // => 0.93
(gs get("bestModel")) predict([[5, 60]])   // => [false]
```

`bestModel` is the best combination fitted on all the rows, ready to use. Its cross-validated
score is a little optimistic, since the same folds chose it; for a fair final number, search on
the training rows and score the winner once on a test set held out from the start.

## Where next

- [Models](models.md): every model's options and methods, and how to write your own
- [Preparing data](preparing-data.md): scaling, filling in missing values, pipelines and your
  own steps
- [Metrics](metrics.md): each metric, the positive class, and more than two classes
- [Choosing a model](model-selection.md): splits, folds, cross-validation and grid search in
  full
