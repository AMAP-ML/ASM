"""Regression checks for fresh fixed-shape optimizers."""

import unittest

import torch
from asm import ASM, RECIPES
from serial_replay import SerialReplay


class TestReplay(unittest.TestCase):
    def setUp(self):
        self.r = RECIPES["vit-s"]

    def compare(self, device):
        torch.manual_seed(7)
        ref = [
            torch.randn(*shape, device=device) for shape in [(8, 12), (12, 8), (8, 8)]
        ]
        test = [p.clone() for p in ref]
        a = ASM(ref, self.r, half_start=True)
        b = SerialReplay(test, self.r)
        self.assertEqual(b.graph is not None, device == "cuda")
        for x, y in zip(ref, test):
            self.assertTrue(torch.equal(x, y))
            self.assertEqual(b.state[y]["buffer"].count_nonzero().item(), 0)
        n = self.r.steps
        for t in [
            1,
            2,
            self.r.warmup,
            self.r.transition,
            n // 5,
            n // 5 + 1,
            n // 3,
            n // 2,
            n - 1,
            n,
        ]:
            for x, y in zip(ref, test):
                x.grad = y.grad = torch.zeros_like(x) if t == 1 else torch.randn_like(x)
            for opt in (a, b):
                opt.param_groups[0]["step"] = t - 1
                opt.step()
                self.assertEqual(opt.param_groups[0]["step"], t)
            for x, y in zip(ref, test):
                self.assertTrue(torch.equal(x, y))
                self.assertTrue(torch.equal(a.state[x]["buffer"], b.state[y]["buffer"]))

    def test_cpu_update(self):
        self.compare("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_graph_replay(self):
        self.compare("cuda")

    def test_dense_input_and_state(self):
        w = torch.ones(4, 4)
        opt = SerialReplay([w], self.r)
        with self.assertRaisesRegex(RuntimeError, "dense"):
            opt.step()
        w.grad = torch.ones_like(w).to_sparse()
        with self.assertRaisesRegex(RuntimeError, "dense"):
            opt.step()
        w.grad = torch.ones_like(w)
        opt.state[w]["buffer"] = torch.ones_like(w)
        with self.assertRaisesRegex(RuntimeError, "rebuild"):
            opt.step()
        self.assertEqual(opt.param_groups[0]["step"], 0)
        with self.assertRaises(NotImplementedError):
            opt.load_state_dict(opt.state_dict())

    def test_reject_unsupported_setup(self):
        for p in [
            torch.ones(4),
            torch.ones(3, 4).t(),
            torch.ones(4, 4, dtype=torch.float64),
        ]:
            with self.assertRaises(ValueError):
                SerialReplay([p], self.r)
        w = torch.ones(4, 4)
        opt = SerialReplay([w], self.r)
        with self.assertRaises(ValueError):
            opt.step(lambda: None)
        opt.param_groups[0]["momentum"] = 0.1
        with self.assertRaisesRegex(RuntimeError, "configuration"):
            opt.step()


if __name__ == "__main__":
    unittest.main()
