import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from multi_opd.cli import parser
from multi_opd.data import Domain, read_prompts
from multi_opd.lora import Adapters, GatedLinear
from multi_opd.metrics import evaluate, recovery
from multi_opd.objective import opd_loss, overlap_bound, step_limit
from multi_opd.rollout import Rollout, action_logps, response_mask
from multi_opd.trainer import Trainer, domain_gradient


class PolicyTests(unittest.TestCase):
    def test_exact_policy_gradient_and_hessian(self):
        # All responses of a two-action policy with early stopping. The second
        # distribution depends on the same parameter as the first one.
        w = torch.tensor([0.8, -0.4], dtype=torch.double, requires_grad=True)
        root = w.log_softmax(0)
        child = (w.flip(0) * 2).log_softmax(0)
        actions = torch.stack(
            [
                torch.stack([root[0], w[0] * 0]),
                torch.stack([root[1], child[0]]),
                torch.stack([root[1], child[1]]),
            ]
        )
        q = torch.tensor([[0.25, 1], [0.75, 0.6], [0.75, 0.4]], dtype=torch.double).log()
        prob = actions.sum(-1).exp()
        exact = (prob * (actions - q).sum(-1)).sum()
        mask = torch.tensor([[1, 0], [1, 1], [1, 1]])
        samples = torch.stack([opd_loss(s[None], t[None], m[None]) for s, t, m in zip(actions, q, mask)])
        expected = (prob.detach() * samples).sum()

        def derivatives(value):
            (grad,) = torch.autograd.grad(value, w, create_graph=True, retain_graph=True)
            hess = torch.stack([torch.autograd.grad(x, w, retain_graph=True)[0] for x in grad])
            return value, grad, hess

        for actual, target in zip(derivatives(expected), derivatives(exact)):
            torch.testing.assert_close(actual, target, rtol=1e-10, atol=1e-12)

    def test_mask_reference_and_eos(self):
        lp = torch.tensor([[-1.0, -2.0, float("nan")]], requires_grad=True)
        teacher = torch.tensor([[-2.0, -4.0, float("-inf")]], requires_grad=True)
        valid, truncated = response_mask(torch.tensor([[4, 2, 2], [3, 1, 3], [7, 5, 4]]), [1, 2])
        self.assertEqual(truncated.tolist(), [False, False, True])
        self.assertEqual(valid[0].tolist(), [True, True, False])
        loss = opd_loss(lp, teacher, valid[:1])
        ref = torch.tensor([-2.5, -4.3])
        self.assertAlmostEqual(loss.item(), ((lp[0, :2] - ref) - (teacher[0, :2] - ref)).sum().item())
        loss.backward()
        torch.testing.assert_close(lp.grad, torch.tensor([[3.0, 2.0, 0.0]]))
        self.assertIsNone(teacher.grad)

    def test_bounds(self):
        self.assertAlmostEqual(step_limit(2, 2, 1, 0.02), 0.1)
        self.assertAlmostEqual(overlap_bound(0.08, 4, 0.02), 0.6)
        with self.assertRaises(ValueError):
            overlap_bound(-0.01)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(5, 3)
        self.q_proj = nn.Linear(3, 5, bias=False)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.q_proj(self.embed(input_ids)))


def sample(prompts):
    for x, y in prompts:
        yield Rollout(
            torch.tensor([[x, y]]),
            torch.ones(1, 2, dtype=torch.long),
            torch.tensor([[-2.8]]),
            torch.tensor([False]),
        )


class MetaTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(21)
        self.support = [(0, 1), (1, 2)]
        self.query = [(2, 1), (3, 4)]

    def fixture(self, mode="gmopd"):
        a = Adapters(Toy(), 2, mode, ["q_proj"])
        with torch.no_grad():
            a.bank[1].normal_()
        return a

    def test_equation_9_and_merge(self):
        layer = GatedLinear(nn.Linear(3, 4), 2)
        x = torch.randn(2, 3)
        torch.testing.assert_close(layer(x), layer.base(x))
        with torch.no_grad():
            layer.B.normal_()
            layer.omega.copy_(torch.tensor([0.0, 0.65]))
        expected = layer.base(x) + x @ (layer.B @ torch.diag(layer.omega) @ layer.A).T
        torch.testing.assert_close(layer(x), expected)
        torch.testing.assert_close(layer.merge()(x), expected)

    @staticmethod
    def loss(a, prompts):
        values = []
        for b in sample(prompts):
            lp = action_logps(a.model, b.ids, b.attention, 1)
            values.append(opd_loss(lp, b.teacher, b.mask))
        return torch.stack(values).mean()

    def test_meta_hvp_matches_differentiated_one_step(self):
        for mode in ("gmopd", "no-gate"):
            a = self.fixture(mode)
            eta = 0.15
            initial = self.loss(a, self.support)
            bank = torch.autograd.grad(initial, a.bank, retain_graph=True)
            g = torch.autograd.grad(initial, a.inner, create_graph=True)
            fast = [p - eta * grad for p, grad in zip(a.inner, g)]
            if a.gates:
                fast = [x.clamp(0, 1) for x in fast]
            with a.adapted(fast):
                meta = self.loss(a, self.query)
            target = torch.autograd.grad(meta, a.inner)
            phases = []

            def capture(prompts, phases=phases, a=a):
                phases.append((prompts, bool(a.model.q_proj.fast)))
                return sample(prompts)

            domain_gradient(a, capture, self.support, self.query, eta, 1.0)
            self.assertEqual(phases, [(self.support, False), (self.query, True)])
            self.assertFalse(a.model.q_proj.fast)
            for param, expected in zip(a.inner, target):
                torch.testing.assert_close(param.grad, expected)
            if a.gates:
                for param, expected in zip(a.bank, bank):
                    torch.testing.assert_close(param.grad, expected)

    def test_weights_freezing_and_ablations(self):
        for mode in ("gmopd", "no-meta", "no-gate", "mopd"):
            a = self.fixture(mode)
            original = a.model.q_proj.base.weight.clone()
            trainer = Trainer(a, 3)
            sentinel = a.bank[1].clone()
            report = trainer.step(
                [
                    ("math", 0.3, sample, self.support, self.query),
                    ("code", 0.7, sample, self.query, self.support),
                ],
                eta=0.01,
            )
            self.assertEqual(bool(a.inner), "adapted" in report["domains"]["math"])
            self.assertEqual(bool(a.gates), mode in ("gmopd", "no-meta"))
            self.assertFalse(torch.equal(sentinel, a.bank[1]))
            self.assertTrue(torch.equal(original, a.model.q_proj.base.weight))
            self.assertIsNone(a.model.embed.weight.grad)
            self.assertTrue(all(0 <= x <= 1 for x in a.model.q_proj.omega))

    def test_domain_weighting(self):
        a = self.fixture()
        params = a.bank + a.gates
        domain_gradient(a, sample, self.support, self.query, 0.1, 1.0)
        first = [p.grad.clone() for p in params]
        a.model.zero_grad()
        domain_gradient(a, sample, self.query, self.support, 0.1, 1.0)
        second = [p.grad.clone() for p in params]
        a.model.zero_grad()
        domain_gradient(a, sample, self.support, self.query, 0.1, 0.3)
        domain_gradient(a, sample, self.query, self.support, 0.1, 0.7)
        for p, x, y in zip(params, first, second):
            torch.testing.assert_close(p.grad, 0.3 * x + 0.7 * y)

    def test_prompt_split_across_workers(self):
        d = Domain("a", "teacher", 1.0, list(range(12)))
        splits = [d.split(random.Random(3), 8, 4, rank, 2) for rank in range(2)]
        self.assertEqual(len({p for batches in splits for batch in batches for p in batch}), 12)
        with self.assertRaises(ValueError):
            d.split(random.Random(3), 10, 3)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "requires pyarrow")
    def test_verl_parquet(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as root:
            prompts = [[{"role": "user", "content": value}] for value in ("a", "b", "a")]
            path = Path(root) / "data.parquet"
            pq.write_table(pa.table({"prompt": prompts}), path)
            self.assertEqual(read_prompts(path), prompts[:2])

    def test_metrics(self):
        scores = {
            "student": {"a": 4.0, "b": 6.0},
            "initial": {"a": 1.0, "b": 2.0},
            "teacher": {"a": 3.0, "b": 7.0},
            "route_opd": {"a": 2.0, "b": 6.0},
            "after": {"b": {"a": 3.5}},
        }
        out = evaluate(scores)
        self.assertAlmostEqual(out["RecT"]["macro"], 1.15)
        self.assertAlmostEqual(out["RecT"]["lower_tail"], 0.8)
        self.assertAlmostEqual(out["RecOPD"]["macro"], 2.0)
        self.assertEqual(out["interference"]["b"], {"a": -0.5})
        with self.assertRaises(ValueError):
            recovery(scores["student"], scores["initial"], scores["initial"])

    def test_table_one(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "table1_scores.json"
        result = evaluate(json.loads(path.read_text(encoding="utf-8")))
        self.assertEqual(round(result["RecT"]["macro"], 2), 1.27)
        self.assertEqual(round(result["RecT"]["worst"], 2), 1.09)
        self.assertEqual(round(result["RecOPD"]["macro"], 2), 1.30)

    def test_paper_defaults(self):
        args = parser().parse_args(
            ["train", "--student", "x", "--domains", "d", "--output", "y", "--steps", "1"]
        )
        self.assertEqual(
            (args.rank, args.inner_prompts, args.meta_prompts, args.max_new_tokens), (64, 256, 128, 16384)
        )
        self.assertEqual((args.lora_lr, args.gate_lr), (5e-6, 1e-3))


if __name__ == "__main__":
    unittest.main()
