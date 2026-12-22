"""Exact, lazy execution of the archived MiniBatchKMeans input recipe.

No clustering approximation is introduced. Large matrices expose exactly the
rows requested by the installed sklearn 1.6.1 fit implementation. Unused final
point labels are omitted. An unchanged deterministic baseline is reused only
when none of the rows read by its fit changed and no row was dropped.
"""
import ast
import inspect
import textwrap

import numpy as np
import sklearn
from sklearn.cluster import MiniBatchKMeans
from sklearn.cluster import _kmeans as implementation
from sklearn.utils.extmath import row_norms


def _make_lazy_fit():
    assert sklearn.__version__ == "1.6.1"
    tree = ast.parse(textwrap.dedent(inspect.getsource(MiniBatchKMeans.fit)))
    function = tree.body[0]
    function.decorator_list = []
    function.name = "_lazy_fit"
    replacements = []
    for node in function.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        name = node.value.func.id if isinstance(node.value.func, ast.Name) else ""
        if name == "validate_data":
            assert len(node.targets) == 1 and node.targets[0].id == "X"
            node.value = ast.Name(id="X", ctx=ast.Load())
            replacements.append(name)
        elif name == "row_norms":
            assert node.targets[0].id == "x_squared_norms"
            node.value = ast.Attribute(
                value=ast.Name(id="X", ctx=ast.Load()), attr="squared_norms", ctx=ast.Load()
            )
            replacements.append(name)
    assert replacements == ["validate_data", "row_norms"]
    ast.fix_missing_locations(tree)
    namespace = vars(implementation).copy()
    exec(compile(tree, inspect.getsourcefile(MiniBatchKMeans.fit), "exec"), namespace)
    return namespace["_lazy_fit"]


LAZY_FIT = _make_lazy_fit()


class _Norms:
    def __init__(self, owner):
        self.owner = owner

    def __getitem__(self, indices):
        return row_norms(self.owner[indices], squared=True)


class Overlay:
    def __init__(self, base, hits=None, changed=None, retained=None, trace=False):
        self.base = base
        self.hits = np.asarray([] if hits is None else hits, dtype=int)
        self.changed = changed
        self.retained = retained
        self.shape = (len(base) if retained is None else len(retained), base.shape[1])
        self.dtype = base.dtype
        self.squared_norms = _Norms(self)
        self.seen = np.zeros(len(base), bool) if trace else None

    def __getitem__(self, indices):
        indices = np.asarray(indices)
        rows = indices if self.retained is None else self.retained[indices]
        if self.seen is not None:
            self.seen[rows] = True
        values = self.base[rows].copy()
        if len(self.hits):
            pos = np.searchsorted(self.hits, rows)
            match = pos < len(self.hits)
            match &= self.hits[np.minimum(pos, len(self.hits) - 1)] == rows
            values[match] = self.changed[pos[match]]
        return values


def centres(view, k=64):
    n = view.shape[0]
    if n <= k:
        return view[np.arange(n)]
    model = MiniBatchKMeans(
        n_clusters=k, random_state=0, n_init=3, batch_size=1024, compute_labels=False
    )
    if n <= 3072:
        return model.fit(view[np.arange(n)]).cluster_centers_.astype(np.float32)
    return LAZY_FIT(model, view).cluster_centers_.astype(np.float32)


class ExactContext:
    def __init__(self, part, vectors, base, rich, environment=None):
        self.part = part.tocsr()
        self.columns = self.part.tocsc()
        self.vectors = vectors
        self.base = base
        self.rich = rich
        self.environment = environment
        assert base.dtype == np.float32
        assert (rich >= 2).all() and np.isfinite(base).all()
        assert (np.linalg.norm(base, axis=1) > 1e-12).all()
        self.base_rq = (
            None
            if environment is None
            else np.quantile(environment, np.linspace(0.1, 0.9, 5), axis=0).astype(np.float32)
        )
        original = Overlay(base, trace=True)
        self.base_centres = centres(original)
        self.baseline_reads = original.seen

    def overlay(self, focal):
        if focal is None:
            return (Overlay(self.base), np.asarray([], int), None)
        focal = np.asarray(focal, int)
        hits = np.unique(
            np.concatenate(
                [
                    self.columns.indices[self.columns.indptr[q] : self.columns.indptr[q + 1]]
                    for q in focal
                ]
            )
        )
        if not len(hits):
            return (Overlay(self.base), hits, None)
        altered = self.part[hits].copy()
        keep = ~np.isin(altered.indices, focal)
        altered.data[~keep] = 0
        altered.eliminate_zeros()
        assert not np.isin(altered.indices, focal).any()
        remaining = np.asarray(altered.sum(axis=1)).ravel()
        changed = np.asarray(altered @ self.vectors, np.float32) / np.maximum(1, remaining)[:, None]
        valid = (remaining >= 2) & (np.linalg.norm(changed, axis=1) > 1e-12)
        retained = None
        if not valid.all():
            mask = np.ones(len(self.base), bool)
            mask[hits[~valid]] = False
            retained = np.flatnonzero(mask)
        return (Overlay(self.base, hits, changed, retained), hits, remaining)

    def make(self, focal=None):
        (view, hits, _) = self.overlay(focal)
        n = view.shape[0]
        C = np.zeros((64, self.base.shape[1]), np.float32)
        mask = np.zeros(64, bool)
        rq = None if self.environment is None else np.zeros_like(self.base_rq)
        reused = False
        if n >= 20:
            unchanged = view.retained is None and (not self.baseline_reads[hits].any())
            cc = self.base_centres if unchanged else centres(view)
            reused = unchanged
            k = min(64, n)
            C[:k] = cc / np.maximum(np.linalg.norm(cc, axis=1, keepdims=True), 1e-09)
            mask[:k] = True
            if rq is not None:
                rq[:] = (
                    self.base_rq
                    if view.retained is None
                    else np.quantile(
                        self.environment[view.retained], np.linspace(0.1, 0.9, 5), axis=0
                    )
                )
        return (C, mask, rq, n, reused)
