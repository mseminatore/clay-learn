# Preparing data

[← Back to the README](../README.md)

- [Rows and labels](#rows-and-labels)
- [Scaling](#scaling)
- [Filling in missing values](#filling-in-missing-values)
- [Fewer columns: PCA](#fewer-columns-pca)
- [Pipelines](#pipelines)
- [Your own step](#your-own-step)

## Rows and labels

Models take their data as rows: an Array with one row per sample, each row an Array of numbers,
all the same length. Labels (or a regressor's targets) are an Array with one value per row.

```clay
import("learn")
x = [[5.1, 3.5], [4.9, 3.0], [6.7, 3.1], [6.3, 2.5]]
y = ["setosa", "setosa", "versicolor", "versicolor"]
(Learn knnClassifier(#{k: 1}) fit(x, y)) predict([[6.5, 3.0]])   // => [versicolor]
```

Labels can be numbers, strings or booleans, mixed if you like; they are sorted for `classes`
(numbers by value, strings byte by byte, `false` before `true`). Two more forms are accepted, so
the targets of a neural network can be used as they are: one-hot rows (`[0, 1, 0]`) count as the
index of their largest value, and one-value rows (`[1]`) as that value.

```clay continue
Learn accuracy([[1, 0], [0, 1], [0, 1]], [0, 1, 0])   // => 0.6666667
```

A [DataFrame](https://github.com/mseminatore/clay-dataframe) (anything with `toMatrix`) is turned
into its rows, and so is an [AnnData](https://github.com/mseminatore/clay-ann) (anything with
`toArray`). A Series, or anything else with `toArray`, works for labels.

```clay norun
import("dataframe")
import("learn")

df = DataFrame readCsv("students.csv")
x = df select(["hours", "practice"])
y = df col("passed")
model = Learn logisticRegression fit(x, y)
```

Models refuse `nil` in their rows; [fill the gaps first](#filling-in-missing-values). The
scalers and the imputer accept it.

## Scaling

Many models compare or add up columns: k-NN's distances, and logistic regression's penalty on
the weights. Columns measured on different scales then count differently: a column in thousands
outweighs one in units. A scaler puts them on the same footing.

| Made by | Turns each column into | Learns |
|---|---|---|
| `Learn standardScaler` | (value − mean) / standard deviation: mean 0 and standard deviation 1 | `means`, `stds` |
| `Learn minMaxScaler` | (value − min) / (max − min): 0 to 1 over the training range | `mins`, `maxs` |

A scaler is fitted on the training rows and then transforms any rows the same way. `fitTransform`
does both on the same rows.

```clay
import("learn")
train = [[1, 100], [3, 300]]
sc = Learn standardScaler fit(train)
sc means                                 // => [2, 200]
sc stds                                  // => [1, 100]
sc transform([[2, 200], [3, 400]])       // => [[0, 0], [1, 2]]

mm = Learn minMaxScaler fit(train)
mm transform([[2, 200], [5, 0]])         // => [[0.5, 0.5], [2, -0.5]]
```

A test row outside the training range goes outside 0..1: the scaler doesn't clip. The standard
deviation is the population's (dividing by n), as scikit-learn's `StandardScaler` uses. A column
with no spread is only shifted, and `nil` stays `nil` and is left out of the statistics, so a
scaler can go before an imputer.

```clay continue
(Learn standardScaler fit([[1, nil], [3, 5], [nil, 5]])) transform([[3, nil], [1, 5]])   // => [[1, nil], [-1, 0]]
```

## Filling in missing values

`Learn knnImputer` fills each `nil` from the training rows most like the row: the mean of that
column over the `k` nearest training rows that have a value there.

```clay
import("learn")
train = [[1, 10], [2, 20], [3, 30], [nil, 40]]
imp = Learn knnImputer(#{k: 2}) fit(train)
imp transform([[2.5, nil], [nil, 35]])   // => [[2.5, 25], [2.5, 35]]
```

`[2.5, nil]` is nearest (by its first column) to `[2, 20]` and `[3, 30]`, so its gap is 25.
`[nil, 35]` is nearest (by its second) to the rows with 30 and 40, but the one with 40 has no
first column, so the two nearest that have one are 30's and 20's, and its gap is 2.5.

To find the nearest rows it measures the distance over the columns both rows have, each scaled to
mean 0 and standard deviation 1 (so no column outweighs the rest), and scales the result up for
the columns it had to leave out, as scikit-learn's `KNNImputer` does. When no training row shares
a column with the row, the gap gets the training mean.

| Option | |
|---|---|
| `k` | how many neighbours (5) |
| `weights` | `"uniform"` (the default) or `"distance"`: nearer rows count more |
| `cols` | with a DataFrame: the columns to use and fill (by default, the numeric ones) |

Given a DataFrame, the imputer fills its numeric columns and gives back a DataFrame, its other
columns untouched:

```clay norun
imp = Learn knnImputer(#{k: 5}) fit(df)
filled = imp transform(df)
```

Simpler fills (each column's mean, median or most common value, or a constant) are in the
dataframe brick as `DataFrame fillNil`, or are a few lines as [your own step](#your-own-step).

## Fewer columns: PCA

When columns go together, a few combinations of them can carry nearly everything the rows say.
Principal component analysis (`Learn pca`) finds those combinations: the direction in which
the rows spread out most, then the most spread at right angles to it, and so on. Each row's
coordinates along the first few are new, fewer columns. Here are eight students' marks in maths,
physics, reading and writing:

```clay
import("learn")
x = [[82, 78, 60, 58], [45, 50, 72, 75], [90, 88, 85, 80], [60, 58, 40, 45],
     [70, 75, 90, 88], [55, 52, 65, 60], [95, 92, 50, 55], [40, 45, 80, 82]]
round2 = { |v| Math round(v * 100) / 100.0 }

pca = Learn pca(#{nComponents: 2}) fit(x)
(pca explainedVarianceRatio) map { |r| Math round(r * 1000) / 1000.0 }   // => [0.596, 0.397]
(pca components) map { |c| c map { |w| round2(w) } } // => [[0.73, 0.62, -0.2, -0.21], [0.16, 0.25, 0.72, 0.62]]
((pca transform(x)) slice(0, 2)) map { |r| r map { |v| round2(v) } }   // => [[21.09, -6.71], [-29.16, -0.31]]
```

Two components keep over 99% of the spread of the four columns. The first weighs maths and
physics against reading and writing: how far a student leans to the sciences. The second adds up
all four, reading and writing most: roughly how well a student does overall. (A component's sign is
arbitrary; as in scikit-learn, each is turned so that its largest weight is positive.)

`nComponents` can also be a share of the variance to keep: the fewest components whose
`explainedVarianceRatio` add up to more than it.

```clay continue
(Learn pca(#{nComponents: 0.99}) fit(x)) nComponents     // => 2
```

| Option | |
|---|---|
| `nComponents` | how many components to keep (all: the smaller of the rows and columns), or a fraction between 0 and 1 of the variance to keep |
| `whiten` | divide each component's coordinates by its standard deviation, so each has variance 1 (`false`) |

| Method | Gives |
|---|---|
| `fit(x)`, `transform(x)`, `fitTransform(x)` | as for a scaler: `transform` gives each row's coordinates along the components |
| `inverseTransform(z)` | rows back from coordinates: the same rows again with every component kept, otherwise the nearest rows the kept components can describe |
| `components` | a row of weights over the columns for each component, largest spread first |
| `explainedVariance`, `explainedVarianceRatio` | each component's variance, and its share of the columns' total variance |
| `singularValues`, `mean`, `nComponents` | the singular values, the columns' means (which `transform` subtracts), and how many components it kept |

PCA centers the columns but doesn't scale them, so a column with a large spread, in large units,
takes the first component for itself. Unless the columns share their units, as the marks above
do, standardize them first, in a pipeline. It is also a step in a pipeline, before a model:

```clay continue
y = [72, 61, 88, 50, 81, 58, 75, 62]
m = Learn pipeline([Learn standardScaler, Learn pca(#{nComponents: 2}), Learn linearRegression]) fit(x, y)
Math round((m score(x, y)) * 1000) / 1000.0   // => 0.996
```

It is scikit-learn's `PCA`, with the same components, signs and variances. It works out the
singular value decomposition of the centered rows (a QR factorization, then Jacobi rotations),
which keeps the small components accurate in 32-bit floats: about 25 ms for 768 rows of 8
columns.

## Pipelines

A pipeline chains steps that prepare the rows (anything with `fit` and `transform`) and ends with
a model, and is used as one model:

```clay
import("learn")
x = [[1, 100], [2, 300], [3, 200], [10, 900], [11, 700], [12, 800]]
y = [0, 0, 0, 1, 1, 1]
model = Learn pipeline([Learn standardScaler, Learn knnClassifier(#{k: 3})]) fit(x, y)
model predict([[2, 800], [11, 200]])     // => [0, 1]
model score(x, y)                        // => 1
```

`fit` fits the first step on the rows and transforms them, fits the next step on the result, and
so on, then fits the model. `predict`, `predictProba` and `score` send new rows through the same
fitted steps. `steps` gives the steps, `model` the last one, and `transform(x)` the rows as the
model sees them:

```clay continue
model transform([[2, 800]])              // => [[-0.98393464, 0.9649013]]
(model model) k                          // => 3
```

Why not scale everything once, before splitting? Because then the scaler has learned from the
test rows (their mean and spread), and a model scored on them looks better than it will on new
data. Inside a pipeline the steps learn from the training rows only, and in cross-validation
from each fold's training rows only, so nothing leaks in:

```clay continue
cv = Learn crossValidate({ Learn pipeline([Learn standardScaler, Learn knnClassifier(#{k: 1})]) }, x, y, #{k: 3, seed: 1})
cv get("mean")                           // => 1
```

Pass `crossValidate` a block that makes a new pipeline, as here, so each fold gets fresh steps.

## Your own step

A step is any object with `fit(x)` (returning itself) and `transform(x)`. Here is one that fills
each `nil` with its column's training mean:

```clay
import("learn")

MeanFill = Object clone {
    means = nil
    fit(x) {
        means = (0..((x at(0)) size - 1)) map { |j|
            vals = (x map { |r| r at(j) }) filter { |v| v != nil }
            (vals reduce(0.0) { |a, v| a + v }) / vals size
        }
        self
    }
    transform(x) { x map { |r| (0..(r size - 1)) map { |j| (r at(j)) ?? (means at(j)) } } }
}

MeanFill clone fit([[1, 10], [3, nil], [nil, 30]]) transform([[nil, nil]])   // => [[2, 20]]

x = [[1, 10], [2, nil], [3, 30], [nil, 80], [9, 90], [8, nil]]
y = [0, 0, 0, 1, 1, 1]
model = Learn pipeline([MeanFill clone, Learn standardScaler, Learn logisticRegression]) fit(x, y)
model predict([[2, 20], [9, nil]])       // => [0, 1]
```

A step learns from the rows only: a pipeline calls its `fit(x)` without the labels. In
cross-validation, make a new step per fold (`MeanFill clone`) in the block, as for a model.
