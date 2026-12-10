# learn

Machine learning for [Clay](https://github.com/mseminatore/clay) beyond neural networks:
k-nearest neighbours, linear, ridge and logistic regression, k-means clustering and baselines; scaling, filling in missing values and
pipelines; the usual metrics; and train/test splits, cross-validation and grid search to choose
between models. Networks from the [ann](https://github.com/mseminatore/clay-ann) brick work as
models too, so every model is trained, tested and scored the same way. If you've used
scikit-learn, it will feel familiar: see [Coming from scikit-learn](docs/coming-from-scikit-learn.md).

Data are Arrays of rows of numbers, one row per sample (a DataFrame from the
[dataframe](https://github.com/mseminatore/clay-dataframe) brick works too), and labels are an
Array of any values. Everything is made by `Learn`:

```clay
import("learn")

// hours studied and practice-test score, and whether each student passed
x = [[4.2, 52], [9.3, 89], [2.7, 25], [0.6, 53], [3.1, 46], [7.2, 69], [7.8, 64], [5.4, 78],
     [3.1, 67], [9.2, 87], [9.3, 76], [4.4, 20], [4.1, 59], [6.1, 59], [7.1, 62], [6.2, 66],
     [4.3, 69], [4.4, 56], [6.5, 54], [9.2, 61], [0.5, 42], [0.9, 54], [7.6, 73], [4.6, 60]]
y = [false, true, false, false, false, true, true, true, false, false, true, false,
     false, true, true, true, false, false, false, true, false, false, true, true]

// hold out a quarter of the students, train on the rest, and test
[xTrain, xTest, yTrain, yTest] = Learn split(x, y, #{test: 0.25, seed: 4, stratify: true})
model = Learn pipeline([Learn standardScaler, Learn logisticRegression]) fit(xTrain, yTrain)
model predict([[8, 80], [2, 40]])                  // => [true, false]
Learn accuracy(yTest, model predict(xTest))        // => 0.8333333

// or cross-validate: train and test on each of 5 folds, so every student is tested once
cv = Learn crossValidate({ Learn pipeline([Learn standardScaler, Learn knnClassifier(#{k: 5})]) },
                         x, y, #{k: 5, seed: 1, metric: "rocAuc"})
Math round((cv get("mean")) * 100) / 100.0          // => 0.93
```

## What's in it

- **Models:** k-nearest neighbours (classifier and regressor), linear and ridge regression,
  logistic regression (two classes or more), baselines to beat, and [ann](https://github.com/mseminatore/clay-ann) networks. Each has
  `fit`, `predict` and `score`, and classifiers `predictProba`. Your own models work too.
- **Clustering:** k-means, with k-means++ starts, and the silhouette score to choose `k`.
- **Preparing data:** standard and min-max scaling, a k-NN imputer for missing values, PCA, and
  pipelines that chain them with a model.
- **Metrics:** accuracy, confusion matrix, precision, recall, f1 and a report; ROC curves, ROC AUC
  and log loss; MSE, RMSE, MAE and R²; the silhouette score.
- **Choosing a model:** train/test splits, k-fold and stratified folds, cross-validation with
  any metrics, and grid search over a model's settings.
- **Speed:** the optional [learn-native](https://github.com/mseminatore/clay-learn-native) brick
  runs k-NN, the imputer, logistic regression's fitting, k-means and the silhouette score in C,
  with the same results, 5 to 70 times faster.

## Documentation

- [A worked example](docs/guide.md): a small problem from start to finish: a baseline, k-NN,
  scaling and pipelines, logistic regression, reading the metrics, cross-validation and a grid
  search
- [Models](docs/models.md): each model's options and methods, ann networks, writing your own
  model, and learn-native
- [Clustering](docs/clustering.md): k-means, choosing the number of clusters with the elbow and
  the silhouette score, and the starting centers
- [Preparing data](docs/preparing-data.md): rows and labels, scaling, filling in missing values,
  fewer columns with PCA, pipelines and your own steps
- [Metrics](docs/metrics.md): each metric, the positive class, more than two classes, ROC and
  log loss, and which metric to use
- [Choosing a model](docs/model-selection.md): splits, folds, cross-validation, grid search, and
  keeping the test rows out of the model
- [Coming from scikit-learn](docs/coming-from-scikit-learn.md): scikit-learn's calls side by side
  with learn's

## Install

```sh
clay bricks add github.com/mseminatore/clay-learn learn
```

then `import("learn")`. It needs Clay 0.3.17 or later, and is plain Clay: no C compiler needed.
For k-NN, the imputer, logistic regression, k-means and the silhouette in C, add learn-native too:

```sh
clay bricks add github.com/mseminatore/clay-learn-native learn-native
```

## Develop

```sh
clay tests/test_learn.clay     # the brick's tests
clay tests/test_docs.clay      # every example in README.md and docs/ runs and gives what it shows
```

`.github/workflows/test.yml` runs both on Linux, macOS and Windows for every push and pull request.
