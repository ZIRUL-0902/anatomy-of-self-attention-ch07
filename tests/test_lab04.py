"""Verify the numeric cells used by Lab 04 and the scientific figure command."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import nbformat
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/lab04-single-head-attention-from-scratch.ipynb"
FIGURE_DIR = ROOT / "assets/figures/ch07"
FIGURE_NAMES = {
    "ch07-01-qkv-projection-walkthrough.png",
    "ch07-02-query-key-score-matrix.png",
    "ch07-03-row-wise-softmax-walkthrough.png",
    "ch07-04-weighted-value-output-matrix.png",
}


def setUpModule():
    global lab, fig, case, result
    if not NOTEBOOK.exists():
        raise AssertionError(f"Missing {NOTEBOOK.name}")
    from scripts import generate_ch07_figures as fig
    lab = fig.load_lab_cells("lab-core", "lab-reference", "lab-assessment")
    case = lab["canonical_case"]()
    result = lab["self_attention_forward"](*lab["forward_inputs"](case), include_contributions=True)


class ProjectionTests(unittest.TestCase):
    def test_embedding_retrieves_expected_rows_in_order(self):
        np.testing.assert_array_equal(case["token_ids"], [2, 3, 4])
        np.testing.assert_array_equal(case["X"], [[.2,.1,-.4,.7],[.3,.8,.1,-.2],[.6,-.1,.5,.4]])
        actual = lab["embedding_lookup"](case["E"], [4, 2, 4])
        self.assertEqual(actual.shape, (3, 4))
        np.testing.assert_array_equal(actual, case["X"][[2, 0, 2]])

    def test_embedding_rejects_invalid_indices_or_table(self):
        fn = lab["embedding_lookup"]
        for ids in ([], [-1], [8], [3.0], [[3]], [True], ["2"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                fn(case["E"], ids)
        with self.assertRaises(ValueError):
            fn([1, 2, 3], [0])
        with self.assertRaises(ValueError):
            fn([[np.nan]], [0])

    def test_manual_matmul_matches_rectangular_hand_calculation(self):
        a = [[1, 2, 3], [-1, 0, 4]]
        b = [[1, 2], [0, 1], [2, -1]]
        actual = lab["matmul_manual"](a, b)
        self.assertEqual(actual.dtype, np.float64)
        np.testing.assert_array_equal(actual, [[7, 1], [7, -6]])
        np.testing.assert_allclose(actual, np.asarray(a) @ b)

    def test_manual_numerics_reject_invalid_inputs(self):
        for a, b in (([], []), ([[1, 2]], [[3]]), ([1], [[1]]),
                     ([[np.nan]], [[1]]), ([[1 + 0j]], [[1]]), ([["1"]], [[1]])):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                lab["matmul_manual"](a, b)
        with self.assertRaises(ValueError):
            lab["dot_product_manual"]([1, 2], [1])

    def test_projections_are_shared_across_positions(self):
        indices = [2, 0, 2]
        X = case["X"][indices]
        fn = lab["self_attention_forward"]
        known_shapes = {"Q": (3, 2), "K": (3, 2), "V": (3, 3)}
        reordered = fn(X, case["W_Q"], case["W_K"], case["W_V"])
        for name, shape in known_shapes.items():
            self.assertEqual(result[name].shape, shape)
            manual = lab["matmul_manual"](X, case[f"W_{name}"])
            np.testing.assert_allclose(manual, reordered[name], atol=1e-12, rtol=0)
            np.testing.assert_allclose(reordered[name], result[name][indices], atol=1e-12, rtol=0)
        np.testing.assert_allclose(result["Q"][1, 0], .4, atol=1e-12, rtol=0)

    def test_all_scores_and_key_transpose(self):
        expected = [[.32, .04, .02], [.68, .36, .18], [1.06, .72, .36]]
        self.assertEqual(result["K_T"].shape, (2, 3))
        np.testing.assert_array_equal(result["K_T"], result["K"].T)
        np.testing.assert_allclose(result["S"], expected, atol=1e-12, rtol=0)
        for i, j in np.ndindex(3, 3):
            self.assertAlmostEqual(lab["dot_product_manual"](result["Q"][i], result["K"][j]), expected[i][j])
        self.assertFalse(np.allclose(result["S"], result["S"].T))


class SoftmaxTests(unittest.TestCase):
    def test_complete_trace_matches_independent_reference(self):
        trace = lab["softmax_trace"](result["L"])
        for key in ("m", "U", "R", "D", "A"):
            np.testing.assert_allclose(trace[key], lab["ROUNDED_REFERENCE"][key], atol=1e-8, rtol=0)
        np.testing.assert_array_equal(trace["U"].max(axis=1), [0, 0, 0])
        self.assertTrue(np.all((trace["R"] >= 0) & (trace["R"] <= 1)))
        self.assertTrue(np.all(trace["D"] > 0))
        np.testing.assert_allclose(trace["A"].sum(axis=1), 1, atol=1e-12, rtol=0)

    def test_axes_uniform_and_translation(self):
        softmax = lab["softmax"]
        np.testing.assert_allclose(softmax([7,7,7]), [1/3]*3)
        x = np.array([[-2.,-1,0],[-6.,-8,-9]])
        rows = softmax(x)
        np.testing.assert_allclose(rows, softmax(x + 1000), atol=1e-12, rtol=0)
        np.testing.assert_allclose(rows.sum(axis=1), 1)
        columns = softmax(x, axis=0)
        np.testing.assert_allclose(columns.sum(axis=0), 1)
        self.assertFalse(np.allclose(rows, columns))

    def test_large_finite_scores(self):
        f = lab["softmax"]
        np.testing.assert_allclose(f([1000,1001,1002]), [.09003057,.24472847,.66524096],
                                   atol=1e-8, rtol=0)
        with np.errstate(over="raise", invalid="raise"):
            np.testing.assert_array_equal(f([-1e308, 1e308]), [0, 1])

    def test_invalid_arrays_and_axes(self):
        for x, axis in (([], -1), ([np.inf], -1), ([np.nan], -1), ([1j], -1), (["1"], -1),
                        ([1,2], 1), ([1,2], -2), ([1,2], .0), ([1], True)):
            with self.subTest(x=x, axis=axis), self.assertRaises(ValueError):
                lab["softmax"](x, axis)


class ForwardTests(unittest.TestCase):
    def test_canonical_values_and_all_19_shapes(self):
        data = dict(case, **result)
        self.assertEqual(len(lab["EXPECTED_SHAPES"]), 19)
        for name, expected in lab["EXPECTED_SHAPES"].items():
            with self.subTest(name=name):
                self.assertEqual(data[name].shape, expected)
                np.testing.assert_allclose(data[name], lab["ROUNDED_REFERENCE"][name],
                                           atol=1e-8, rtol=0)

    def test_all_contributions_and_three_aggregations(self):
        C = lab["weighted_contributions_manual"](result["A"], result["V"])
        np.testing.assert_allclose(C, lab["ROUNDED_REFERENCE"]["C"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(C, result["C"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(C.sum(axis=1), result["Z"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(lab["matmul_manual"](result["A"], result["V"]), result["Z"],
                                   atol=1e-12, rtol=0)
        self.assertTrue(np.all(result["Z"] >= result["V"].min(axis=0) - 1e-12))
        self.assertTrue(np.all(result["Z"] <= result["V"].max(axis=0) + 1e-12))

    def test_canonical_manual_and_single_query_trace(self):
        manual = lab["self_attention_manual"](*lab["forward_inputs"](case))
        self.assertEqual(set(result), set(manual))
        for name, actual in result.items():
            with self.subTest(name=name):
                np.testing.assert_allclose(manual[name], actual, atol=1e-12, rtol=0)
        single = lab["single_query_attention_manual"](result["Q"][1], result["K"], result["V"])
        for name in ("S","L","m","U","R","D","A","C","Z"):
            np.testing.assert_allclose(single[name], result[name][1], atol=1e-12, rtol=0)

    def test_assessment_cases_have_independent_expected_answers(self):
        for problem, reference in lab["assessment_cases"]():
            for name in ("self_attention_manual", "self_attention_forward"):
                with self.subTest(assessment=problem["X"].shape, path=name):
                    actual = lab[name](*lab["forward_inputs"](problem), include_contributions=True)
                    for key, expected in reference.items():
                        np.testing.assert_allclose(actual[key], expected, atol=1e-12, rtol=0)
                    self.assertTrue(np.isfinite(actual["Z"]).all())

    def test_seeded_forward_cases_and_rectangular_queries(self):
        rng = np.random.default_rng(42)
        for n, d_model, d_k, d_v in ((5, 4, 2, 3), (1, 3, 1, 4), (2, 4, 3, 1)):
            args = [rng.standard_normal(pair) for pair in (
                (n, d_model), (d_model, d_k), (d_model, d_k), (d_model, d_v))]
            a = lab["self_attention_manual"](*args)
            b = lab["self_attention_forward"](*args, include_contributions=True)
            for name in a:
                np.testing.assert_allclose(a[name], b[name], atol=1e-12, rtol=1e-12)
            self.assertEqual(b["Z"].shape, (n, d_v))
        q, k, v = (rng.standard_normal(s) for s in ((2,4),(5,4),(5,3)))
        out = lab["projected_attention"](q,k,v,include_contributions=True)
        self.assertEqual(out["C"].shape, (2,5,3))
        self.assertEqual(out["Z"].shape, (2,3))

    def test_forward_rejects_incompatible_nonfinite_and_overflow(self):
        X, W_Q, W_K, W_V = lab["forward_inputs"](case)
        for fn in ("self_attention_forward","self_attention_manual"):
            for args in ((X[:0],W_Q,W_K,W_V), (X[0],W_Q,W_K,W_V),
                         (X,W_Q[:3],W_K,W_V), (X,W_Q,W_K[:,:1],W_V),
                         (X,W_Q,W_K,W_V + 1j), (X*1e308,W_Q*1e308,W_K,W_V)):
                with self.subTest(path=fn), self.assertRaises(ValueError):
                    lab[fn](*args)
        with self.assertRaises(ValueError):
            lab["projected_attention"](result["Q"], result["K"], result["V"][:2])

    def test_value_and_query_invariants(self):
        Q, K, V = (result[k] for k in "QKV")
        forward = lab["projected_attention"]
        constant = np.broadcast_to([1.,4.,9.], V.shape)
        new_values = forward(Q,K,constant)
        np.testing.assert_array_equal(new_values["A"], result["A"])
        np.testing.assert_allclose(new_values["Z"], constant, atol=1e-12, rtol=0)
        V = V.copy()
        V[:,1] = 2.5
        np.testing.assert_allclose(forward(Q,K,V)["Z"][:,1], 2.5, atol=1e-12, rtol=0)
        changed = Q.copy()
        changed[1] = 0
        new_queries = forward(changed,K,result["V"])
        np.testing.assert_array_equal(new_queries["Z"][[0,2]], result["Z"][[0,2]])
        np.testing.assert_allclose(new_queries["A"][1], [1/3]*3)
        self.assertFalse(np.allclose(new_queries["Z"][1], result["Z"][1]))


class InspectorTests(unittest.TestCase):
    def setUp(self):
        self.inspector = lab["AttentionInspector"](*(result[name] for name in "QKV"))

    def test_default_query_edit_and_reset(self):
        initial = self.inspector.compute()
        for k in ("S","A","C","Z"):
            np.testing.assert_array_equal(initial[k], result[k])
        self.inspector.set_query(1, [0,0])
        changed = self.inspector.compute()
        np.testing.assert_allclose(changed["A"][1], [1/3]*3)
        np.testing.assert_array_equal(changed["A"][[0,2]], initial["A"][[0,2]])
        np.testing.assert_array_equal(self.inspector.K, result["K"])
        self.inspector.reset()
        np.testing.assert_array_equal(self.inspector.compute()["Z"], result["Z"])

    def test_value_edit_recomputes_outputs_only(self):
        self.inspector.set_value(1, result["V"][1] + [0,0,2])
        edited = self.inspector.compute()
        np.testing.assert_array_equal(edited["A"], result["A"])
        np.testing.assert_array_equal(edited["Z"][:,:2], result["Z"][:,:2])
        np.testing.assert_allclose(edited["Z"][:,2] - result["Z"][:,2], 2*result["A"][:,1])
        self.inspector.reset()
        np.testing.assert_array_equal(self.inspector.V, result["V"])

    def test_multiplier_and_no_scaling(self):
        self.inspector.multiplier = 2
        np.testing.assert_allclose(self.inspector.compute()["L"], 2*result["L"])
        self.inspector.standard_scaling = False
        np.testing.assert_allclose(self.inspector.compute()["L"], 2*result["S"])
        self.inspector.multiplier = 0
        np.testing.assert_allclose(self.inspector.compute()["A"], np.full((3,3), 1/3))
        self.inspector.reset()
        self.assertEqual(self.inspector.multiplier, 1)
        self.assertTrue(self.inspector.standard_scaling)


class ArtifactTests(unittest.TestCase):
    def test_notebook_and_export_structure(self):
        nbformat.validate(nbformat.read(NOTEBOOK, as_version=4))
        with (ROOT / "reports/lab04-intermediate-results.json").open() as file:
            data = json.load(file, parse_constant=lambda value: self.fail(f"Non-finite JSON: {value}"))
        self.assertEqual(data["tokens"], ["the","robot","moves"])
        self.assertEqual(data["dimensions"], {"n":3,"d_model":4,"d_k":2,"d_v":3})
        self.assertEqual(len(data["validation"]["canonical_reference"]), 19)
        for name, shape in lab["EXPECTED_SHAPES"].items():
            self.assertEqual(data["shapes"][name], list(shape))
            np.testing.assert_allclose(data[name], dict(case, **result)[name], atol=1e-12, rtol=0)

    def test_figure_data_matches_all_notebook_intermediates(self):
        data = fig.figure_data()
        for name in ("X","W_Q","W_K","W_V", "Q","K","K_T","V","S","L","m","U","R","D","A","C","Z"):
            np.testing.assert_array_equal(data[name], dict(case, **result)[name])
        np.testing.assert_allclose(data["C"].sum(axis=1), data["Z"], atol=1e-12, rtol=0)

    def test_pngs_and_reproducible_generation(self):
        self.assertEqual({p.name for p in FIGURE_DIR.glob("*.png")}, FIGURE_NAMES)
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, str(ROOT/"scripts/generate_ch07_figures.py"),
                            "--output-dir", tmp], check=True, cwd=tmp, capture_output=True)
            self.assertEqual({p.name for p in Path(tmp).glob("*.png")}, FIGURE_NAMES)
            for name in FIGURE_NAMES:
                with self.subTest(name=name):
                    for path in (FIGURE_DIR/name, Path(tmp)/name):
                        with Image.open(path) as image:
                            self.assertEqual(image.format, "PNG")
                            self.assertEqual(image.size, (4800,2700))
                            self.assertAlmostEqual(image.info["dpi"][0], 300, places=1)
                            self.assertAlmostEqual(image.info["dpi"][1], 300, places=1)
                            image.verify()


if __name__ == "__main__":
    unittest.main()
