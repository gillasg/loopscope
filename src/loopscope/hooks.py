"""Forward-hook visit collector and loop patcher for decoder layers.

Duck-typed over torch modules: layers are nn.Modules called once per
visit; their forward returns a tuple whose [0] is the hidden state
(batch, seq, hidden). The collector records, per call and in call order,
the last-position input and output vectors. The patcher rewrites the
last-position output during later loops (donor transplant / zeroing).

`extract_last`/`clone` go through minimal tensor protocol (getitem with
(b, -1, :) slice, .clone(), .detach()) so synthetic fakes can test the
call-order logic without torch installed.
"""
import copy


def _last_pos(hidden):
    vec = hidden[:, -1, :]
    detach = getattr(vec, "detach", None)
    return detach() if callable(detach) else vec


def _with_last_pos(hidden, vec):
    out = hidden.clone()
    out[:, -1, :] = vec
    return out


class VisitCollector:
    """Records input+output last-position hidden per layer call, in order."""

    def __init__(self, layers):
        self.layers = list(layers)
        self.inputs = []    # per visit: last-pos input vector
        self.outputs = []   # per visit: last-pos output vector
        self.layer_of_visit = []
        self._handles = []

    def _make_hook(self, layer_idx):
        def hook(module, inputs, output):
            self.layer_of_visit.append(layer_idx)
            self.inputs.append(_last_pos(inputs[0]))
            hidden = output[0] if isinstance(output, tuple) else output
            self.outputs.append(_last_pos(hidden))
        return hook

    def attach(self):
        for i, layer in enumerate(self.layers):
            self._handles.append(layer.register_forward_hook(self._make_hook(i)))
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def reset(self):
        self.inputs, self.outputs, self.layer_of_visit = [], [], []

    def visit_count(self):
        return len(self.outputs)


class LoopPatcher:
    """Last-position transplant during loop >= 2 (visits after the first
    full pass over physical layers).

    mode="donor": replacement vectors per physical layer (donor loop-1
    per-layer outputs at last position).
    mode="zero":  replacement is zeros_like.
    """

    def __init__(self, layers, num_physical, replacements, mode):
        assert mode in ("donor", "zero")
        self.layers = list(layers)
        self.num_physical = num_physical
        self.replacements = replacements  # list per physical layer or None
        self.mode = mode
        self.visit_counter = 0
        self._handles = []

    def _make_hook(self, layer_idx):
        def hook(module, inputs, output):
            visit = self.visit_counter
            self.visit_counter += 1
            if visit < self.num_physical:
                return output  # loop 1: untouched
            hidden = output[0] if isinstance(output, tuple) else output
            if self.mode == "donor":
                vec = self.replacements[layer_idx]
            else:
                vec = hidden.new_zeros((hidden.shape[0], hidden.shape[2])) \
                    if hasattr(hidden, "new_zeros") else None
                if vec is None:
                    raise TypeError("zero mode needs tensor with new_zeros")
            patched = _with_last_pos(hidden, vec)
            if isinstance(output, tuple):
                return (patched,) + tuple(output[1:])
            return patched
        return hook

    def reset_counter(self):
        self.visit_counter = 0

    def attach(self):
        for i, layer in enumerate(self.layers):
            self._handles.append(layer.register_forward_hook(self._make_hook(i)))
        self.visit_counter = 0
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []


def clone_vecs(vecs):
    return [copy.deepcopy(v) for v in vecs]
