"""Exact sklearn seeding with immutable float64 conversions cached per input.

The random draws, trial selection, distance block sizes, BLAS operations,
rounding to float32 and MiniBatchKMeans updates are unchanged.
"""
import ast
import inspect
import textwrap

import numpy as np
from exact_context import LAZY_FIT, ExactContext
from sklearn.cluster import MiniBatchKMeans, _kmeans
from sklearn.utils.extmath import row_norms, safe_sparse_dot


class CachedDistances:
    def __init__(self, Y):
        assert Y.dtype == np.float32 and Y.ndim == 2
        self.Y = Y
        self.double = Y.astype(np.float64)
        self.norms = row_norms(self.double, squared=True)[None, :]

    def __call__(self, X, Y, Y_norm_squared=None, squared=False):
        assert Y is self.Y and squared and (X is not Y)
        (m, n) = (X.shape[0], Y.shape[0])
        f = X.shape[1]
        memory = max(((m + n) * f + m * n) / 10, 10 * 2**17)
        batch = max(int((-2 * f + np.sqrt((2 * f) ** 2 + 4 * memory)) / 2), 1)
        result = np.empty((m, n), np.float32)
        for xs in range(0, m, batch):
            xx = X[xs : xs + batch].astype(np.float64)
            norm = row_norms(xx, squared=True)[:, None]
            for ys in range(0, n, batch):
                d = -2 * safe_sparse_dot(xx, self.double[ys : ys + batch].T, dense_output=True)
                d += norm
                d += self.norms[:, ys : ys + batch]
                result[xs : xs + batch, ys : ys + batch] = d.astype(np.float32, copy=False)
        np.maximum(result, 0, out=result)
        return result


def _compile(function, namespace, name=None, initial=None):
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    node = tree.body[0]
    node.decorator_list = []
    if name:
        node.name = name
    if initial:
        node.body.insert(1, ast.parse(initial).body[0])
    ast.fix_missing_locations(tree)
    space = dict(function.__globals__)
    space.update(namespace)
    exec(compile(tree, inspect.getsourcefile(function), "exec"), space)
    return space[node.name]


PLUSPLUS = _compile(
    _kmeans._kmeans_plusplus,
    dict(CachedDistances=CachedDistances),
    initial="_euclidean_distances = CachedDistances(X)",
)
INIT = _compile(MiniBatchKMeans._init_centroids, dict(_kmeans_plusplus=PLUSPLUS))


class CachedKMeans(MiniBatchKMeans):
    _init_centroids = INIT


def centres(view, k=64):
    n = view.shape[0]
    if n <= k:
        return view[np.arange(n)]
    model = CachedKMeans(
        n_clusters=k, random_state=0, n_init=3, batch_size=1024, compute_labels=False
    )
    if n <= 3072:
        return model.fit(view[np.arange(n)]).cluster_centers_.astype(np.float32)
    return LAZY_FIT(model, view).cluster_centers_.astype(np.float32)


INITIALISE = _compile(ExactContext.__init__, dict(centres=centres))
MAKE = _compile(ExactContext.make, dict(centres=centres))


class CachedContext(ExactContext):
    def __init__(self, part, vectors, base, rich, environment=None):
        INITIALISE(self, part, np.ascontiguousarray(vectors), base, rich, environment)

    make = MAKE
