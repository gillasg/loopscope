"""Synthetic hook tests with fake modules/tensors (no torch, no weights)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopscope.hooks import LoopPatcher, VisitCollector  # noqa: E402


class FakeTensor:
    """Supports [:, -1, :], clone, detach, new_zeros, item assignment."""
    def __init__(self, rows):
        self.rows = [list(r) for r in rows]  # rows: per batch -> per seq vec

    @property
    def shape(self):
        return (len(self.rows), len(self.rows[0]), len(self.rows[0][0]))

    def __getitem__(self, key):
        assert key[1] == -1 and key[2] == slice(None)
        return FakeVec([self.rows[b][-1] for b in range(len(self.rows))])

    def __setitem__(self, key, vec):
        vals = vec.rows if isinstance(vec, FakeTensor) else vec.values
        for b in range(len(self.rows)):
            self.rows[b][-1] = list(vals[b])

    def clone(self):
        return FakeTensor(self.rows)

    def detach(self):
        return self

    def new_zeros(self, shape):
        b, h = shape
        return FakeTensor([[0.0] * h for _ in range(b)])

    def tolist(self):
        return self.rows


class FakeVec:
    def __init__(self, values):
        self.values = [list(v) for v in values]

    def detach(self):
        return self


class FakeLayer:
    """Applies x + delta (per seq position) and fires registered hooks."""
    def __init__(self, delta):
        self.delta = delta
        self.hooks = []

    def register_forward_hook(self, fn):
        self.hooks.append(fn)
        outer = self

        class Handle:
            def remove(self):
                outer.hooks.remove(fn)
        return Handle()

    def __call__(self, hidden):
        out_rows = []
        for b in range(len(hidden.rows)):
            row = []
            for vec in hidden.rows[b]:
                row.append([v + self.delta for v in vec])
            out_rows.append(row)
        out = FakeTensor(out_rows)
        result = (out,)
        for fn in self.hooks:
            r = fn(self, (hidden,), result)
            if r is not None:
                result = r
        return result


def make_stack(n_layers=3, loops=2):
    layers = [FakeLayer(delta=float(i + 1)) for i in range(n_layers)]
    h = FakeTensor([[[0.0, 0.0], [10.0, 10.0]]])

    def run(hidden, patcher=None):
        for _ in range(loops):
            for layer in layers:
                hidden = layer(hidden)[0]
        return hidden
    return layers, h, run


def test_collector_visit_order_and_count():
    layers, h, run = make_stack()
    col = VisitCollector(layers).attach()
    run(h)
    col.detach()
    assert col.visit_count() == 6  # 3 layers x 2 loops
    assert col.layer_of_visit == [0, 1, 2, 0, 1, 2]
    # last-pos input of visit 0 is the prompt last token [10,10]
    assert col.inputs[0].values == [[10.0, 10.0]]
    # output of visit 5 (layer2 loop2): 10 + (1+2+3)*2
    assert col.outputs[5].values == [[22.0, 22.0]]


def test_patcher_donor_only_second_loop():
    layers, h, run = make_stack()
    donor = [FakeVec([[100.0, 100.0]]) for _ in range(3)]
    patcher = LoopPatcher(layers, 3, donor, mode="donor").attach()
    out = run(h)
    patcher.detach()
    # loop2 last-pos outputs replaced by donor each layer -> final 100
    assert out.rows[0][-1] == [100.0, 100.0]
    # non-last positions untouched by patch: 0 + (1+2+3)*2 = 12
    assert out.rows[0][0] == [12.0, 12.0]


def test_patcher_zero_second_loop():
    layers, h, run = make_stack()
    patcher = LoopPatcher(layers, 3, None, mode="zero").attach()
    out = run(h)
    patcher.detach()
    assert out.rows[0][-1] == [0.0, 0.0]
