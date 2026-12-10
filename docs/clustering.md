# Clustering

[← Back to the README](../README.md)

- [k-means](#k-means)
- [Choosing k](#choosing-k)
- [Options and methods](#options-and-methods)
- [Starting centers](#starting-centers)

Clustering finds groups of rows that lie close together, with no labels to learn from: kinds of
customers, of patients, of days. learn has k-means, and the silhouette score to judge how well
the rows fall into clusters.

## k-means

k-means splits the rows into `k` clusters, each with a center, the mean of its rows, and puts
each row in the cluster of the nearest center. Here are 18 customers of a shop: how many times
they came in a month, and what they spent on average each time:

```clay
import("learn")
x = [[2, 118], [1, 135], [3, 110], [2, 125], [1, 140], [3, 128],
     [12, 22], [14, 28], [11, 25], [13, 19], [15, 30], [12, 26],
     [6, 58], [7, 64], [5, 61], [6, 70], [8, 55], [7, 66]]

model = Learn pipeline([Learn standardScaler, Learn kMeans(#{k: 3, seed: 1})]) fit(x)
model predict(x)          // => [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0]
```

The pipeline scales the columns first: k-means measures distances, which add up the columns, so
without it a few dollars of spending would count as much as a dozen visits. The cluster numbers,
0 to 2, are just names; they come out in the order the centers were found. To describe each
cluster in the columns' own units, take the mean of its rows:

```clay continue
labels = model predict(x)
means = (0..2) map { |c|
    rows = (0..(x size - 1)) filter { |i| labels at(i) == c }
    [0, 1] map { |j| Math round((rows map { |i| (x at(i)) at(j) }) avg) }
}
means                     // => [[7, 62], [2, 126], [13, 25]]
```

Cluster 1 is the occasional big spenders, cluster 2 the regulars who spend a little, and
cluster 0 the ones between. New customers go to the cluster of the nearest center:

```clay continue
model predict([[2, 130], [10, 30]])   // => [1, 2]
```

## Choosing k

k-means finds as many clusters as it is asked for, so the question is which `k` fits the rows.
`inertia`, the sum of each row's squared distance to its center, always falls as `k` grows (with
a cluster for every row it is 0), but it falls steeply until `k` reaches the clusters that are
really there, and slowly after: look for the bend, the "elbow".

```clay continue
scaled = (Learn standardScaler fit(x)) transform(x)
(1..6) map { |k| Math round((Learn kMeans(#{k: k, nInit: 10, seed: 1}) fit(scaled)) inertia * 10) / 10.0 }   // => [36, 9.5, 1.4, 1, 0.6, 0.4]
```

From 36 to 9.5 to 1.4, then hardly lower: the bend is at 3. (`nInit: 10` starts each fit ten
times and keeps the best, so that a poor start doesn't put a bump in the curve.)

The silhouette score is sharper. For each row it compares the mean distance to the rows of its
own cluster, `a`, with the mean distance to the rows of the nearest other cluster, `b`:
`(b - a) / max(a, b)`, from -1 (the row would fit better in the other cluster) through 0 (on the
border) to 1 (well inside its own). `Learn silhouette` gives the mean over the rows; the best `k`
has the highest:

```clay continue
round2 = { |v| Math round(v * 100) / 100.0 }
(2..6) map { |k| round2(Learn silhouette(scaled, Learn kMeans(#{k: k, seed: 1}) fitPredict(scaled))) }   // => [0.64, 0.76, 0.68, 0.61, 0.54]
```

Three clusters, clearly. `Learn silhouetteSamples` gives each row's own score, to find the rows
that sit between clusters. The score needs 2 to n − 1 clusters, and takes any labels, so it can
also check how well known classes separate. It measures every distance between two rows: about
a second for 768 rows in Clay, or a fiftieth of that with
[learn-native](models.md#faster-with-learn-native).

With more than two columns, [PCA](preparing-data.md#fewer-columns-pca) brings the rows down to
two coordinates to plot them, colored by cluster.

A grid search over `k` doesn't help here: a k-means model's `score` is minus its inertia, as in
scikit-learn, and that always prefers more clusters.

## Options and methods

| Option | |
|---|---|
| `k` | the number of clusters (8) |
| `init` | how to choose the starting centers: `"k-means++"` (the default), `"random"`, or an Array of `k` rows. See [Starting centers](#starting-centers) |
| `nInit` | how many times to start, keeping the fit with the smallest inertia (1, or 10 with `"random"`) |
| `maxIter` | the most iterations from one start (300) |
| `tol` | stop when the centers moved, in all, less than this times the mean of the columns' variances (0.0001) |
| `seed` | for the starting centers, so the fit repeats exactly (`nil`: different every run) |

| Method | Gives |
|---|---|
| `fit(x)` | finds the clusters, and returns the model (labels, if given, are ignored) |
| `labels` | each training row's cluster, 0 to `k` − 1 |
| `fitPredict(x)` | `fit(x)`, then its `labels` |
| `predict(x)` | the cluster of each row's nearest center |
| `centers` | each cluster's center: `k` rows |
| `transform(x)` | each row's distance to each center: a row of `k` distances for each row |
| `inertia` | the sum of each training row's squared distance to its center |
| `score(x)` | minus the inertia of `x`: higher is better, as for every other score |
| `nIter`, `converged` | how many iterations the kept start took, and whether it stopped because no row changed cluster or the centers stopped moving (false only if it stopped at `maxIter`) |

```clay continue
km = Learn kMeans(#{k: 3, seed: 1}) fit(scaled)
(km centers) size         // => 3
km converged              // => true
((km transform([scaled at(0)])) at(0)) map { |d| round2(d) }   // => [1.65, 0.19, 3.24]
```

It is Lloyd's algorithm, as in scikit-learn's `KMeans`: put each row in the cluster of its
nearest center, move each center to the mean of its rows, and repeat until no row changes
cluster. A cluster that ends up with no rows takes the row farthest from its center. From the
same starting centers it finds the same clusters as scikit-learn. In Clay it takes about a
fifth of a second for 768 rows of 8 columns and 3 clusters, from one start;
[learn-native](models.md#faster-with-learn-native) does the work in a tenth of that or less.

## Starting centers

Where k-means ends up depends on where it starts: it only ever improves on its starting centers,
and can settle on clusters that aren't the best. The default, `"k-means++"` (as in
scikit-learn), spreads the starting centers out: the first is a row at random, and each next one
is drawn with each row's chance in proportion to its squared distance from the centers so far,
trying a few rows and keeping the best. `"random"` takes `k` different rows at random.

Use `seed` for a fit that repeats. For more certainty, start several times with `nInit` and
keep the best: `Learn kMeans(#{k: 5, nInit: 10, seed: 1})` takes ten times as long. With
starting centers of your own, `nInit` is 1:

```clay continue
Learn kMeans(#{k: 2, init: [[0, 0], [1, 1]]}) fitPredict([[0, 1], [1, 0], [5, 5], [6, 5]])   // => [0, 0, 1, 1]
```
