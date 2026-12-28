"""Offline checks for the opt-in vision experiment."""

import copy
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from asm import RECIPES, angular_delta
from fast_asm import MatrixASM


class MatrixTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.recipe = replace(RECIPES["vit-s"], steps=10, warmup=1, transition=2)

    def test_grouped(self):
        shapes = [(5, 8), (5, 8), (8, 5), (5, 5), (5, 8)]
        p = [torch.randn(size, dtype=torch.float64) for size in shapes]
        p[-1].zero_()
        q = [x.clone() for x in p]
        r = [x.norm() for x in p]
        a = MatrixASM(p, self.recipe, mode="serial")
        b = MatrixASM(q, self.recipe)
        for t in range(10):
            for i, (x, y) in enumerate(zip(p, q)):
                x.grad = y.grad = torch.randn_like(x)
                if i == 0 and t == 0:
                    x.grad.zero_()
                if i == 1 and t % 2:
                    x.grad = y.grad = None
            before = [y.clone() for y in q]
            a.step()
            b.step()
            for i, (x, y) in enumerate(zip(p, q)):
                torch.testing.assert_close(y, x, rtol=1e-11, atol=1e-11)
                torch.testing.assert_close(y.norm(), r[i])
                if y.grad is None or (t == 0 and i == 0):
                    torch.testing.assert_close(y, before[i])
            if t == 4:
                state = copy.deepcopy(b.state_dict())
                b = MatrixASM(q, self.recipe)
                b.load_state_dict(state)
        self.assertEqual(b.param_groups[0]["step"], 10)
        self.assertEqual(q[-1].count_nonzero(), 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            MatrixASM([torch.ones(4)], self.recipe)
        with self.assertRaises(ValueError):
            MatrixASM([torch.ones(2, 2)], RECIPES["127m"])

    @unittest.skipUnless(
        torch.__version__.startswith("2.10."), "PyTorch 2.10.x controls"
    )
    def test_official(self):
        from torch.optim import _muon

        ns = _muon._zeropower_via_newtonschulz
        for shape in [(5, 8), (8, 5), (4, 4)]:
            a = torch.randn(shape)
            b, c = a.clone(), a.clone()
            opt = torch.optim.Muon(
                [a], momentum=0.95, nesterov=True, adjust_lr_fn="original"
            )
            native = MatrixASM([b], self.recipe, mode="native")
            ns_only = MatrixASM([c], self.recipe, mode="ns")
            asm_buf = torch.zeros_like(c)
            for t in (1, 2, 3):
                grad = torch.randn_like(a)
                a.grad = b.grad = c.grad = grad
                with patch.object(
                    _muon, "_zeropower_via_newtonschulz", wraps=ns
                ) as calls:
                    opt.step()
                    prev = b.clone()
                    native.step()
                    ns_only.step()
                self.assertEqual(calls.call_count, 3)
                first, second, third = [v.args for v in calls.call_args_list]
                self.assertEqual(first[1:], second[1:])
                self.assertEqual(first[1:], third[1:])
                self.assertTrue(torch.equal(first[0], second[0]))
                asm_buf.mul_(0.95).add_(grad)
                self.assertTrue(torch.equal(third[0], grad.add(asm_buf, alpha=0.95)))
                if t <= 2:
                    z = prev + angular_delta(
                        prev, ns(*first).float(), self.recipe.theta(t) / 2
                    )
                    torch.testing.assert_close(b, z * (prev.norm() / z.norm()))


if __name__ == "__main__":
    unittest.main()
