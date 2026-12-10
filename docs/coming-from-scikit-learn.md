# Coming from scikit-learn

[← Back to the README](../README.md)

learn follows scikit-learn's design: models with `fit`, `predict` and `predictProba`, transforms
with `fit` and `transform`, pipelines, and the same metrics, cross-validation and grid search.
Names are Clay's camelCase, options go in a Dict, and everything is made by `Learn`. Linear,
ridge and logistic regression fit the same weights as scikit-learn's, and the k-NN imputer fills the same values as
`KNNImputer` does on standardized columns.

| scikit-learn | learn |
|---|---|
| `KNeighborsClassifier(n_neighbors=5)` | `Learn knnClassifier(#{k: 5})` |
| `KNeighborsRegressor(weights="distance")` | `Learn knnRegressor(#{weights: "distance"})` |
| `LinearRegression()`, `Ridge(alpha=0.5)` | `Learn linearRegression`, `Learn ridge(#{alpha: 0.5})` |
| `model.rank_` | `model rank` |
| `LogisticRegression(C=0.5)` | `Learn logisticRegression(#{C: 0.5})` |
| `LogisticRegression(class_weight="balanced")` | `Learn logisticRegression(#{classWeight: "balanced"})` |
| `KMeans(n_clusters=3, n_init=10, random_state=1)` | `Learn kMeans(#{k: 3, nInit: 10, seed: 1})` |
| `kmeans.cluster_centers_`, `labels_`, `inertia_`, `n_iter_` | `km centers`, `km labels`, `km inertia`, `km nIter` |
| `kmeans.fit_predict(X)`, `kmeans.transform(X)` | `km fitPredict(x)`, `km transform(x)` |
| `DummyClassifier(strategy="most_frequent")` | `Learn baseline` |
| `DummyClassifier(strategy="stratified")` | `Learn baseline(#{strategy: "stratified"})` |
| `DummyRegressor(strategy="median")` | `Learn baseline(#{strategy: "median"})` |
| `StandardScaler()`, `MinMaxScaler()` | `Learn standardScaler`, `Learn minMaxScaler` |
| `KNNImputer(n_neighbors=5)` | `Learn knnImputer(#{k: 5})` |
| `PCA(n_components=0.95, whiten=True)` | `Learn pca(#{nComponents: 0.95, whiten: true})` |
| `pca.components_`, `explained_variance_ratio_` | `pca components`, `pca explainedVarianceRatio` |
| `make_pipeline(StandardScaler(), model)` | `Learn pipeline([Learn standardScaler, model])` |
| `model.fit(X, y)` | `model fit(x, y)` |
| `model.predict(X)` | `model predict(x)` |
| `model.predict_proba(X)` | `model predictProba(x)` |
| `model.decision_function(X)` | `model decisionFunction(x)` |
| `model.score(X, y)` | `model score(x, y)` |
| `model.classes_` | `model classes` |
| `model.coef_`, `model.intercept_` | `model coef`, `model intercept` |
| `model.kneighbors(X, n_neighbors=3)` | `model neighbors(row, 3)` (one row) |
| `scaler.mean_`, `scaler.scale_` | `scaler means`, `scaler stds` |
| `pipe[-1]` | `pipe model` |
| `train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)` | `Learn split(x, y, #{test: 0.2, seed: 1, stratify: true})` |
| `KFold(5, shuffle=True, random_state=1).split(X)` | `Learn kFold(x, #{k: 5, seed: 1})` |
| `StratifiedKFold(5).split(X, y)` | `Learn stratifiedKFold(y, #{k: 5})` |
| `cross_val_score(model, X, y, cv=5, scoring="roc_auc")` | `(Learn crossValidate({ model }, x, y, #{k: 5, metric: "rocAuc"})) get("scores")` |
| `cross_validate(model, X, y, scoring=["accuracy", "f1"])` | `Learn crossValidate({ model }, x, y, #{metric: ["accuracy", "f1"]})` |
| `GridSearchCV(model, {"n_neighbors": [3, 5]}).fit(X, y)` | `Learn gridSearch({ \|p\| Learn knnClassifier(p) }, #{k: [3, 5]}, x, y)` |
| `search.best_params_`, `best_score_`, `best_estimator_` | `gs get("best")`, `gs get("bestScore")`, `gs get("bestModel")` |
| `accuracy_score(y, p)` | `Learn accuracy(y, p)` |
| `precision_score(y, p, pos_label="spam")` | `Learn precision(y, p, #{positive: "spam"})` |
| `f1_score(y, p, average="macro")` | `Learn f1(y, p, #{average: "macro"})` |
| `confusion_matrix(y, p)` | `(Learn confusionMatrix(y, p)) get("matrix")` |
| `classification_report(y, p)` | `Learn report(y, p)` |
| `roc_curve(y, s)`, `roc_auc_score(y, s)` | `Learn rocCurve(y, s)`, `Learn rocAuc(y, s)` |
| `log_loss(y, proba)` | `Learn logLoss(y, proba)` |
| `silhouette_score(X, labels)`, `silhouette_samples(X, labels)` | `Learn silhouette(x, labels)`, `Learn silhouetteSamples(x, labels)` |
| `mean_squared_error`, `mean_absolute_error`, `r2_score` | `Learn mse`, `Learn mae`, `Learn r2` (and `Learn rmse`) |

## Differences

- **A block makes the model.** `crossValidate` and `gridSearch` take a block that makes a new,
  unfitted model each time it is called, rather than a model to copy, so each fold starts fresh
  and the block can build anything, a pipeline included. In a grid search the block is given each
  combination of options.
- **Data are Arrays of rows**, not NumPy arrays; a DataFrame from the
  [dataframe](https://github.com/mseminatore/clay-dataframe) brick works too. Labels can be any
  values, and are sorted for `classes` as scikit-learn sorts them.
- **Results are Dicts**: `crossValidate` gives `#{metric, scores, mean, std, lowerIsBetter}`, and
  `gridSearch` `#{best, bestScore, bestModel, results}`.
- **Error metrics are named as errors**: `"mse"`, not `"neg_mean_squared_error"`. learn knows
  that a smaller one is better.
- **Floats are 32-bit**, as all of Clay's are, so results agree with scikit-learn's to about six
  significant digits, not sixteen.
- **The k-NN imputer standardizes the columns** before measuring distances (and fills in the
  original units), so no column outweighs the rest; `KNNImputer` uses the columns as given.
- **Linear and ridge regression** take one target column, not several, and no sample weights.
- **Logistic regression** has only the L2 penalty, and is fitted with Newton's method; it
  stops on the size of the next step as well as the slope, with a smaller default `tol` than
  scikit-learn's, so it stops closer to the minimum.
- **k-means** is Lloyd's algorithm with the greedy k-means++ start, as scikit-learn's default;
  its random numbers differ, so the same seed gives a different start. From the same starting
  centers (`init` as an Array) it finds the same clusters. With rows exactly as far from two
  centers, the two may break the tie differently.
- **Neural networks** come from the [ann](https://github.com/mseminatore/clay-ann) brick, through
  `Learn annClassifier`; see [Models](models.md#ann-networks).
