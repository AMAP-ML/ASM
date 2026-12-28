"""Offline tests, including full model shapes on the meta device."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from asm import ASM, RECIPES, angular_delta, orthogonalize
from data import split_indices, tokens
from train import make_model, optimizers


class AlgorithmTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)

    def test_schedule(self):
        for name, recipe in RECIPES.items():
            with self.subTest(recipe=name):
                self.assertAlmostEqual(recipe.theta(recipe.transition), recipe.peak)
                self.assertGreater(recipe.theta(1), 0)
                self.assertAlmostEqual(recipe.factor(0), 1 / recipe.warmup)
                self.assertAlmostEqual(recipe.factor(recipe.warmup), 1)
                end = 0.1 if recipe.preserve else 0.0
                self.assertAlmostEqual(recipe.factor(recipe.steps), end)
                with self.assertRaises(ValueError):
                    recipe.theta(0)
        self.assertAlmostEqual(RECIPES["300m"].theta(4000), 0.016 / 2**1.2)
        self.assertAlmostEqual(RECIPES["127m"].theta(14400), 0.016 * 0.5 / 7.2)
        self.assertAlmostEqual(RECIPES["127m"].theta(1), 0.016 * (1 / 2000) ** 0.46 * 2 / 160)

    def test_direction_and_ratio(self):
        for shape in [(3, 7), (7, 3), (4, 2, 3, 3)]:
            w = torch.randn(shape, dtype=torch.float64)
            y = orthogonalize(torch.randn_like(w))
            delta = angular_delta(w, y, 0.016)
            self.assertAlmostEqual((delta.norm() / w.norm()).item(), 0.016)
            torch.testing.assert_close(delta / delta.norm(), -y / y.norm())

    def test_zero(self):
        w = torch.randn(4, 3)
        z = torch.zeros_like(w)
        torch.testing.assert_close(orthogonalize(z), z)
        torch.testing.assert_close(angular_delta(z, w, 0.1), z)
        torch.testing.assert_close(angular_delta(w, z, 0.1), z)

    def test_decay_uses_before_step_norm(self):
        r = RECIPES["127m"]
        p = torch.nn.Parameter(torch.randn(7, 3, dtype=torch.float64))
        before = p.detach().clone()
        opt = ASM([p], r)
        p.grad = torch.randn_like(p)
        opt.step()
        delta = p - (1 - 0.01 * r.lr / r.warmup) * before
        self.assertAlmostEqual((delta.norm() / before.norm()).item(), r.theta(1), places=13)
        torch.testing.assert_close(opt.state[p]["buffer"], p.grad)
        previous = p.grad
        p.grad = torch.randn_like(p)
        opt.step()
        torch.testing.assert_close(opt.state[p]["buffer"], 0.95 * previous + p.grad)

    def test_projection_and_restore(self):
        r = RECIPES["vit-s"]
        p = torch.nn.Parameter(torch.randn(4, 2, 3, 3))
        radius = p.norm().item()
        opt = ASM([p], r)
        p.grad = torch.randn_like(p)
        opt.step()
        q = torch.nn.Parameter(p.detach().clone())
        resumed = ASM([q], r)
        resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
        p.grad = q.grad = torch.randn_like(p)
        opt.step()
        resumed.step()
        torch.testing.assert_close(p, q)
        self.assertEqual(resumed.param_groups[0]["step"], 2)
        self.assertAlmostEqual(p.norm().item(), radius, places=5)

    def test_muon_baseline(self):
        r = RECIPES["127m"]
        p = torch.nn.Parameter(torch.randn(8, 2))
        p.grad = torch.randn_like(p)
        lr = r.lr / r.warmup
        expected = p.detach() * (1 - 0.01 * lr) - lr * 2 * orthogonalize(p.grad * 1.95)
        ASM([p], r, baseline=True).step()
        torch.testing.assert_close(p, expected)

    def test_no_vectors(self):
        with self.assertRaises(ValueError):
            ASM([torch.ones(2)], RECIPES["170m"])


class RecipeTests(unittest.TestCase):
    def test_full_model_sizes_and_routes(self):
        sizes = {
            "127m": (127008768, 144),
            "300m": (303759360, 192),
            "170m": (169295616, 70),
            "vit-s": (21376996, 49),
            "resnet50": (23705252, 53),
        }
        for name, (count, nmat) in sizes.items():
            with self.subTest(recipe=name):
                with torch.device("meta"):
                    model = make_model(name)
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                main, aux, _ = optimizers(model, RECIPES[name], "asm")
                matrices = main.param_groups[0]["params"]
                self.assertEqual(len(matrices), nmat)
                others = [p for g in aux.param_groups for p in g["params"]]
                self.assertEqual(len(matrices) + len(others), len(list(model.parameters())))
                self.assertEqual(set(matrices + others), set(model.parameters()))
                if name == "170m":
                    self.assertIs(model.tok_emb.weight, model.lm_head.weight)
                    self.assertIn(model.tok_emb.weight, set(others))

    def test_cifar_split(self):
        train, val = split_indices()
        self.assertEqual((len(train), len(val)), (45000, 5000))
        self.assertEqual(set(train + val), set(range(50000)))

    def test_distributed_shards(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / str(i) for i in range(2)]
            for i, path in enumerate(paths):
                header = np.zeros(256, dtype="<i4")
                header[:3] = [20240520, 1, 17]
                with path.open("wb") as out:
                    header.tofile(out)
                    (np.arange(17, dtype="<u2") + 20 * i).tofile(out)
            streams = [tokens(paths, 1, 4, rank, 2) for rank in range(2)]
            for start in (0, 8, 20, 28, 0):
                for rank, stream in enumerate(streams):
                    x, y = next(stream)
                    torch.testing.assert_close(x[0], torch.arange(4) + start + rank * 4)
                    torch.testing.assert_close(y, x + 1)

    def test_llama_uint32(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tokens"
            np.arange(90000, 90009, dtype="<u4").tofile(path)
            x, y = next(tokens([path], 2, 4, 0, 1, llama=True))
            self.assertEqual(x[0, 0].item(), 90000)
            self.assertEqual(y[-1, -1].item(), 90008)


if __name__ == "__main__":
    unittest.main()
