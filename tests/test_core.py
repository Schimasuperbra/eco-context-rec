"""Small, offline checks that do not access the supporting archive."""
import itertools
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from geometry import Geometry, unit_length
from run_ranker import build_ranker, climate_pair_features
from scipy import sparse
from screening import retrieval, retrieval_from_ranks
from validation import candidate_pool, make_contexts


class GeometryTests(unittest.TestCase):
    def archive(self, n=21):
        # The first context contains a query, its alias and one other member.
        # Removing both must discard that context even though it initially fits well.
        names = np.array(["focal", "alias", "zeta", "alpha", "different"])
        E = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [-1, 0]], np.float32)
        a = SimpleNamespace(
            names=names,
            E=E,
            S=unit_length(E),
            aliases={0: [0, 1], 1: [0, 1]},
            lexical=np.argsort(np.argsort(names)),
        )
        P = np.zeros((n, len(E)), np.float32)
        P[0, [0, 1, 2]] = 1
        P[1, [0, 2, 3]] = 1
        P[2:, [2, 4]] = 1
        return a, sparse.csr_matrix(P)

    def test_exclusion_and_ties(self):
        a, P = self.archive()
        engine = Geometry(a, P, np.arange(len(P.indptr) - 1))
        x = engine.features([0]).iloc[0]
        self.assertEqual(x.selected_plot_ids, 1)
        self.assertEqual(x.n_original_occupied_plots, 2)
        self.assertEqual(x.n_other_residents_min, 2)
        self.assertEqual(x.F, 0)
        self.assertEqual(x.R, 0)
        self.assertEqual(x.nearest_species, "alpha")
        row = next(engine.alternatives(np.array([0])))
        self.assertEqual(row["n_plots"], 20)
        self.assertEqual(row["n_pooled_residents"], 3)
        self.assertEqual(row["pooled_nearest"], 0)

    def test_minimum_support(self):
        a, P = self.archive(20)
        engine = Geometry(a, P, np.arange(20))
        self.assertTrue(engine.features([0]).empty)

    def test_focal_centroids_and_environment(self):
        a, P = self.archive()
        env = np.arange(21, dtype=np.float32)[:, None]
        C, M, rq, n, ix = make_contexts(P, a.E, a.aliases, np.array([0, 1]), env)
        self.assertEqual(ix[0], ix[1])
        self.assertEqual(n[ix[1]], 20)
        self.assertEqual(M[ix[0]].sum(), 20)
        np.testing.assert_array_equal(C[ix[0], 0], [0, 1])
        np.testing.assert_allclose(
            rq[ix[0], :, 0], np.quantile(env[1:, 0], np.linspace(0.1, 0.9, 5))
        )

    def test_context_above_cluster_cutoff(self):
        from cached_context import centres
        from exact_context import Overlay
        from sklearn.cluster import MiniBatchKMeans

        rng = np.random.default_rng(128)
        x = rng.random((101, 5), dtype=np.float32)
        direct = MiniBatchKMeans(
            n_clusters=64, random_state=0, n_init=3, batch_size=1024, compute_labels=False
        )
        expected = direct.fit(x).cluster_centers_
        np.testing.assert_array_equal(centres(Overlay(x)), expected)


class EvaluationTests(unittest.TestCase):
    def test_tied_ranking_against_enumeration(self):
        y = np.array([1, 1, 0, 0, 0], bool)
        score = np.array([2, 1, 1, 1, -1.0])
        stats, above, ties = retrieval(y, score, (1, 2, 3, 5))
        self.assertEqual(stats, retrieval_from_ranks(5, above, ties, (1, 2, 3, 5)))
        exact = np.mean(
            [
                float(score[i] > score[j]) + 0.5 * (score[i] == score[j])
                for i in np.flatnonzero(y)
                for j in np.flatnonzero(~y)
            ]
        )
        self.assertAlmostEqual(stats["pu_auc"], exact)
        for k in (1, 2, 3, 5):
            n = []
            for p in itertools.permutations([1, 2, 3]):
                n.append(y[np.array([0, *p, 4])[:k]].sum())
            self.assertAlmostEqual(stats[f"recall_at_{k}"], np.mean(n) / 2)
            self.assertAlmostEqual(stats[f"precision_at_{k}"], np.mean(n) / k)

    def test_training_label_filters(self):
        lab = {"tr": {"A": [0, 1], "B": [2, 4]}, "te": {"A": [3]}}
        pool = np.arange(6)
        np.testing.assert_array_equal(candidate_pool("A", "random", lab, pool)[0], [2, 3, 4, 5])
        np.testing.assert_array_equal(candidate_pool("A", "cold_species", lab, pool)[0], [3, 5])

    def test_model_shapes(self):
        torch.manual_seed(0)
        species = torch.randn(3, 128)
        C = torch.randn(3, 64, 128)
        mask = torch.arange(64).expand(3, -1) < 20
        mu = np.zeros((3, 36), np.float32)
        rq = np.zeros((2, 5, 36), np.float32)
        extra = climate_pair_features(np.arange(3), np.array([0, 1, 0]), mu, mu + 1, rq)
        self.assertEqual(extra.shape, (3, 146))
        for mode in ("embedding", "climate", "both"):
            net = build_ranker(torch, 128, hidden=16, depth=2, mode=mode, d_clim=146).eval()
            baseline = net(species, C, mask, torch.from_numpy(extra))
            other = C.clone()
            other[:, 20:] = 100
            torch.testing.assert_close(baseline, net(species, other, mask, torch.from_numpy(extra)))
            self.assertTrue(torch.isfinite(baseline).all())


if __name__ == "__main__":
    unittest.main()
