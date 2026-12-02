"""SIGMOID-01A: synthetic numerical/core checks; no product or science runs."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import ruanfis as r
from ruanfis.serialization import _sigmoid_integrity
from ruflex.core import MembershipKind, SigmoidMembershipSpec, VariableSpec
from ruflex.core.membership import membership_from_dict
from ruflex.models.utils import to_backend_variable


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def reference(x, a, c):
    """Independent scalar reference, without torch or the production NumPy spec."""
    def logistic(z):
        if z >= 0:
            return 1 / (1 + math.exp(-z))
        e = math.exp(z)
        return e / (1 + e)
    return np.array([[logistic(float(aj) * (float(xi) - float(cj)))
                      for aj, cj in zip(a, c)] for xi in x])


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-6), (torch.float64, 1e-10)])
def test_formula_and_both_orientations(dtype, tol):
    x = torch.tensor([-4., -1., 0., 0.25, 0.5, 1., 4.], dtype=dtype)
    a, c = (2., -3., 0.), (0.25, -0.5, 2.)
    m = r.SigmoidMembership(c, a, ("rising", "falling", "flat"), working_range=(-3., 3.), dtype=dtype)
    spec = SigmoidMembershipSpec(c, a, m.term_names, working_range=(-3., 3.))
    expected = reference(x.tolist(), a, c)
    actual = m(x).detach().numpy()
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)
    np.testing.assert_allclose(spec.evaluate(x.numpy()), expected, atol=1e-14, rtol=1e-14)
    assert torch.equal(m(x), m(x[:, None]))
    assert np.all(np.diff(actual[:, 0]) > 0) and np.all(np.diff(actual[:, 1]) < 0)
    assert torch.equal(m(m.centers).diag(), torch.full((3,), .5, dtype=dtype))
    assert (actual[:, 2] == .5).all()
    assert m.n_terms == 3 and m.term_names == ("rising", "falling", "flat")
    assert set(dict(m.named_parameters())) == {"centers", "slopes"}
    assert "working_range" not in dict(m.named_parameters())
    assert m.working_range.dtype == dtype
    with pytest.raises(ValueError):
        m(torch.zeros(3, 2))
    with pytest.raises(ValueError):
        spec.evaluate(np.zeros((3, 2)))
    print(f"FORMULA {dtype}: max_abs_error={np.max(np.abs(actual - expected)):.12g}")


@pytest.mark.parametrize("dtype,step,tol,fd_tol", [
    (torch.float32, .002, 1e-6, 2e-4), (torch.float64, 1e-5, 1e-10, 1e-8),
])
def test_analytic_autograd_and_finite_difference(dtype, step, tol, fd_tol):
    x = torch.tensor([-1.2, -.35, .4, 1.1], dtype=dtype, requires_grad=True)
    m = r.SigmoidMembership((.2, -.4, .1), (1.7, -2.3, 0.), working_range=(-2., 2.), dtype=dtype)
    w = torch.tensor([[.5, -.7, .2], [.8, .6, -.4], [-.6, .4, .8], [.2, -.3, .9]], dtype=dtype)
    grad = torch.autograd.grad((m(x) * w).sum(), (m.centers, m.slopes, x))
    c, a, xx = (v.detach().numpy().astype(np.float64) for v in (m.centers, m.slopes, x))
    mu = reference(xx, a, c)
    common = mu * (1 - mu) * w.numpy()
    expected = ((-a * common).sum(axis=0), ((xx[:, None] - c) * common).sum(axis=0), (a * common).sum(axis=1))
    def objective(params):
        cc, aa, xs = params
        mm = r.SigmoidMembership(cc.tolist(), aa.tolist(), working_range=(-2., 2.), dtype=dtype)
        return float((mm(torch.tensor(xs, dtype=dtype)) * w).sum().item())
    errors, fd_errors = [], []
    for j, (g, exact) in enumerate(zip(grad, expected)):
        numerical = np.empty_like(exact)
        for k in range(len(exact)):
            plus, minus = [v.copy() for v in (c, a, xx)], [v.copy() for v in (c, a, xx)]
            plus[j][k] += step
            minus[j][k] -= step
            numerical[k] = (objective(plus) - objective(minus)) / (2 * step)
        np.testing.assert_allclose(g.detach().numpy(), exact, atol=tol, rtol=tol)
        np.testing.assert_allclose(numerical, exact, atol=fd_tol, rtol=fd_tol)
        errors.append(float(np.max(np.abs(g.detach().numpy() - exact))))
        fd_errors.append(float(np.max(np.abs(numerical - exact))))
    print(f"GRADIENT {dtype}: autograd_abs={errors}; finite_difference_abs={fd_errors}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_saturation_finite_values_and_gradients(dtype):
    x = torch.tensor([-1e6, -100., 0., 100., 1e6], dtype=dtype, requires_grad=True)
    m = r.SigmoidMembership((0., 0., 0.), (50., -50., 0.), working_range=(-2., 2.), dtype=dtype)
    y = m(x)
    g = torch.autograd.grad(y.sum(), (x, m.centers, m.slopes))
    assert torch.isfinite(y).all() and all(torch.isfinite(v).all() for v in g)
    np.testing.assert_allclose(y.detach().numpy(), reference(x.detach().tolist(), [50, -50, 0], [0, 0, 0]), atol=1e-7)
    assert y[0, 0] == 0 and y[0, 1] == 1 and y[-1, 0] == 1 and y[-1, 1] == 0
    assert np.isfinite(SigmoidMembershipSpec((0., 0.), (50., -50.), working_range=(-2., 2.)).evaluate(x.detach().numpy())).all()


@pytest.mark.parametrize("centers,slopes,names,bounds", [
    ([], [], None, [-1, 1]), ([0, 1], [1], None, [-1, 1]),
    ([[0]], [[1]], None, [-1, 1]), ([float("nan")], [1], None, [-1, 1]),
    ([0], [float("inf")], None, [-1, 1]), ([0], [1], None, [0, 0]),
    ([0], [1], None, [1, -1]), ([0], [1], None, [-1, float("inf")]),
    ([0], [1], None, [0]), ([0], [1], None, [-1, 0, 1]),
    ([0], [1], [], [-1, 1]), ([0], [1], [""], [-1, 1]),
    ([0, 1], [1, -1], ["same", "same"], [-1, 1]),
    ([0], [1], [1], [-1, 1]), ([0], [1], "x", [-1, 1]),
    ([True], [1], None, [-1, 1]), ([1j], [1], None, [-1, 1]),
])
def test_invalid_parameters(centers, slopes, names, bounds):
    for constructor in (r.SigmoidMembership, SigmoidMembershipSpec):
        with pytest.raises((ValueError, TypeError, RuntimeError)):
            constructor(centers, slopes, names, working_range=bounds)


def test_spec_roundtrip_and_native_bridge():
    spec = SigmoidMembershipSpec((-.5, .7), (-3., 2.), ("low", "high"), working_range=(-2., 2.))
    v = VariableSpec("feature", spec, value_range=(-2., 2.))
    loaded = VariableSpec.from_dict(v.to_dict())
    assert loaded == v and loaded.membership.kind is MembershipKind.SIGMOID
    native = to_backend_variable(r, loaded)
    assert isinstance(native.membership, r.SigmoidMembership)
    x = np.linspace(-3., 3., 25)
    np.testing.assert_allclose(native(torch.tensor(x, dtype=torch.float32)).detach().numpy(), spec.evaluate(x), atol=1e-6)
    for version in (None, 2, True):
        invalid = spec.to_dict(); invalid["version"] = version
        with pytest.raises(ValueError, match="version"):
            membership_from_dict(invalid)
    with pytest.raises(ValueError):
        r.SigmoidMembership((0.,), (1.,), working_range=(1., 1. + 1e-10), dtype=torch.float32)
    with pytest.raises(ValueError):
        r.SigmoidMembership((0.,), (1.,), working_range=(-1., 1.), dtype=torch.float16)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n_terms", [2, 3, 4, 7])
def test_train_only_quantiles_pair_and_extras(dtype, n_terms):
    # Extreme outliers and deliberately disjoint holdout. Only transformed TRAIN
    # is passed to the factory; it does not fit a scaler or inspect holdout.
    train = torch.cat((torch.tensor([-1e5], dtype=dtype), torch.linspace(-2, 2, 101, dtype=dtype), torch.tensor([1e5], dtype=dtype)))
    holdout = torch.tensor([1e9, -1e9], dtype=dtype)
    torch.manual_seed(1)
    m = r.SigmoidMembership.from_train(train, n_terms, dtype=dtype)
    holdout.mul_(99)
    torch.manual_seed(71)
    other = r.SigmoidMembership.from_train(train.flip(0)[:, None], n_terms, dtype=dtype)
    assert all(torch.equal(v, other.state_dict()[k]) for k, v in m.state_dict().items())
    q = np.quantile(train.numpy().astype(float), [.05, .95])
    np.testing.assert_allclose(m.working_range.numpy(), q, atol=1e-6)
    assert m.n_terms == n_terms and m.working_range.abs().max() < 3
    mid = (n_terms - 1) // 2
    assert m.centers[mid] == m.centers[mid + 1]
    assert m.slopes[mid] < 0 and m.slopes[mid + 1] == -m.slopes[mid]
    assert (m.centers > m.working_range[0]).all() and (m.centers < m.working_range[1]).all()
    assert len(torch.unique(m.centers)) == n_terms - 1
    assert torch.allclose(m(m.working_range)[:, mid:mid+2], torch.tensor([[.9, .1], [.1, .9]], dtype=dtype), atol=1e-6)
    grid = torch.linspace(*m.working_range.tolist(), 129, dtype=dtype)
    assert torch.allclose(m(grid)[:, mid:mid+2].sum(dim=1), torch.ones(129, dtype=dtype), atol=1e-6)
    assert r.sigmoid_membership_diagnostics(m)["min_coverage"] >= .5 - 1e-7


@pytest.mark.parametrize("data", [[4.], [4.] * 20, [4.] * 100 + [1e6], [1., 1.00000001], [-1e6] * 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_degenerate_and_narrow_train(data, dtype):
    m = r.SigmoidMembership.from_train(torch.tensor(data, dtype=dtype), 3, dtype=dtype)
    assert m.working_range[1] > m.working_range[0]
    assert torch.isfinite(m.centers).all() and torch.isfinite(m.slopes).all()
    assert (m.slopes != 0).all()
    x = torch.tensor(data, dtype=dtype, requires_grad=True)
    assert all(torch.isfinite(v).all() for v in torch.autograd.grad(m(x).sum(), (m.centers, m.slopes, x)))
    assert r.sigmoid_membership_diagnostics(m)["min_coverage"] >= .5 - 1e-7


@pytest.mark.parametrize("data,n", [(torch.tensor([]), 2), (torch.tensor([float('nan')]), 2), (torch.tensor([float('inf')]), 2), (torch.ones(2, 2), 2), (torch.ones(2), 1), (torch.ones(2), 2.5), (torch.ones(2, dtype=torch.bool), 2)])
def test_invalid_train(data, n):
    with pytest.raises(ValueError):
        r.SigmoidMembership.from_train(data, n)


def test_regularization_and_diagnostics_on_fixed_range():
    m = r.SigmoidMembership((-.5, .8, .1), (2.1, -1.5, 2.8), working_range=(-2., 1.), dtype=torch.float64)
    x = np.linspace(-2., 1., 73)
    mu = reference(x, m.slopes.tolist(), m.centers.tolist())
    overlap = mu.T @ mu / len(x)
    expected_overlap = sum(max(0., overlap[i, j] - .1) for i in range(3) for j in range(i+1, 3))
    coverage = mu.max(axis=1)
    op = r.membership_overlap_penalty(m, max_overlap=.1, num_points=73)
    cp = r.membership_coverage_penalty(m, min_coverage=.99, num_points=73)
    np.testing.assert_allclose(op.item(), expected_overlap, atol=1e-12)
    np.testing.assert_allclose(cp.item(), max(0., .99-coverage.mean()), atol=1e-12)
    assert r.membership_center_order_penalty(m, min_gap=2.).item() == 0
    diag = r.sigmoid_membership_diagnostics(m, 73)
    np.testing.assert_allclose(diag["pairwise_overlap"].numpy(), overlap, atol=1e-12)
    np.testing.assert_allclose(diag["mean_coverage"].item(), coverage.mean(), atol=1e-12)
    np.testing.assert_allclose(diag["min_coverage"].item(), coverage.min(), atol=1e-12)
    np.testing.assert_allclose(diag["term_span"].numpy(), np.ptp(mu, axis=0), atol=1e-12)
    for penalty in (op, cp):
        grads = torch.autograd.grad(penalty, (m.centers, m.slopes), retain_graph=True)
        assert all(torch.isfinite(g).all() and g.abs().max() > 0 for g in grads)
    degenerate = r.SigmoidMembership((100., 100.), (10., 10.), working_range=(-2., 1.))
    d = r.sigmoid_membership_diagnostics(degenerate)
    assert d["mean_coverage"] < .01 and (d["saturated_fraction"] == 1).all() and (d["term_span"] < .01).all()
    assert r.membership_coverage_penalty(degenerate).item() > .5
    flat = r.SigmoidMembership((0.,), (0.,), working_range=(-2., 1.))
    assert r.sigmoid_membership_diagnostics(flat)["term_span"].item() == 0
    assert torch.equal(d["working_range"], torch.tensor([-2., 1.]))
    print(f"REGULARIZERS overlap={op.item():.12g}, coverage={cp.item():.12g}, collapsed_coverage={d['mean_coverage'].item():.12g}")


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-6), (torch.float64, 1e-10)])
def test_existing_rules_firing_and_normalization(dtype, tol):
    x = torch.tensor([[-2., .1], [.2, -.5], [1., 1.5]], dtype=dtype)
    m1 = r.SigmoidMembership((0., .4), (-1.3, 2.), working_range=(-2., 2.), dtype=dtype)
    m2 = r.SigmoidMembership((-.2, .7), (1.1, -2.2), working_range=(-2., 2.), dtype=dtype)
    base = r.RuleBase([r.RuleSpec((r.Antecedent(0, 0), r.Antecedent(1, 1)), gate_init=.2),
                       r.RuleSpec((r.Antecedent(0, 1),), gate_init=-.7),
                       r.RuleSpec((r.Antecedent(1, 0),), gate_init=1.1)])
    layer = r.SugenoDecisionLayer("test", [r.FuzzyVariable("x", m1), r.FuzzyVariable("z", m2)], base, 1).to(dtype)
    y, trace = layer.forward_with_trace(x)
    a = reference(x[:,0].tolist(), m1.slopes.tolist(), m1.centers.tolist())
    b = reference(x[:,1].tolist(), m2.slopes.tolist(), m2.centers.tolist())
    gates = reference([1], layer.rule_logits.tolist(), [0]*3)[0]
    raw = np.stack((np.maximum(a[:,0], layer.epsilon)*np.maximum(b[:,1],layer.epsilon), np.maximum(a[:,1],layer.epsilon), np.maximum(b[:,0],layer.epsilon)), axis=1)*gates
    norm = raw/(raw.sum(axis=1,keepdims=True)+layer.epsilon)
    np.testing.assert_allclose(trace.raw_rule_weights.numpy(),raw,atol=tol,rtol=tol)
    np.testing.assert_allclose(trace.normalized_rule_weights.numpy(),norm,atol=tol,rtol=tol)
    rule_output = np.einsum('bi,rio->bro', x.numpy(), layer.rule_weights.detach().numpy())+layer.rule_bias.detach().numpy()
    np.testing.assert_allclose(y.detach().numpy(), (norm[:,:,None]*rule_output).sum(axis=1),atol=tol,rtol=tol)
    assert (trace.raw_rule_weights.sum(dim=1) > 0).all()
    _, top = layer.forward_with_trace(x, top_k_rules=1)
    assert (top.normalized_rule_weights.ne(0).sum(1) == 1).all()
    print(f"RULES {dtype} max_normalization_error={np.max(np.abs(trace.normalized_rule_weights.numpy()-norm)):.12g}")


def train_native(seed, dtype):
    torch.manual_seed(seed)
    x = torch.linspace(-2., 2., 97, dtype=dtype)[:, None]
    xv = (torch.linspace(-1.98, 1.98, 48, dtype=dtype))[:, None]
    target = lambda a: 2 * torch.sigmoid(3 * (a - .35)) - .8 + .1 * a
    y, yv = target(x), target(xv)
    m = r.SigmoidMembership.from_train(x, 2, dtype=dtype)
    layer = r.build_decision_layer(r.DecisionLayerConfig("synthetic", (r.FuzzyVariable("x", m),), output_dim=1))
    model = r.DeepFuzzyFeatureModel([], layer, input_dim=1).to(dtype)
    m = model.decision_layer.variables[0].membership
    before = {k: v.detach().clone() for k,v in m.named_parameters()}
    before_loss = float((model(xv) - yv).square().mean().item())
    if dtype == torch.float32:
        # Use the existing trainer including its regularizers. It deliberately
        # casts inputs to float32; double testing uses native torch optimization.
        trainer = r.FuzzyTrainer(model, r.TrainingConfig(task_type="regression", max_epochs=600,
            learning_rate=.035, patience=None, batch_size=32, device="cpu",
            membership_overlap_weight=.001, membership_coverage_weight=.001))
        history = trainer.fit(x, y, xv, yv)
        losses = [h.train_loss for h in history.history]
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=.035)
        losses = []
        for _ in range(1000):
            optimizer.zero_grad()
            loss = (model(x)-y).square().mean() + .001*r.membership_coverage_penalty(model)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
    after_loss = float((model(xv) - yv).square().mean().item())
    changes = {k: float((v-before[k]).detach().abs().max().item()) for k,v in m.named_parameters()}
    assert all(v > 1e-3 for v in changes.values())
    assert after_loss < .02 and after_loss < .2 * before_loss
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    return model, xv, losses, before_loss, after_loss, changes


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_training_reproducibility_and_learned_roundtrip(dtype, tmp_path):
    first, x, losses, before, after, changes = train_native(132, dtype)
    second, _, losses2, _, after2, changes2 = train_native(132, dtype)
    assert losses == losses2 and after == after2 and changes == changes2
    assert all(torch.equal(v, second.state_dict()[k]) for k,v in first.state_dict().items())
    path = tmp_path / "learned.pt"
    r.save_model_bundle(first, path, {"synthetic_seed": 132})
    loaded = r.load_model_bundle(path, map_location="cpu")
    assert loaded.metadata == {"synthetic_seed": 132}
    assert loaded.config == r.serialize_model_config(first)
    assert all(torch.equal(v, loaded.model.state_dict()[k]) for k,v in first.state_dict().items())
    assert isinstance(loaded.model.decision_layer.variables[0].membership, r.SigmoidMembership)
    assert torch.equal(first(x), loaded.model(x))
    print(f"TRAIN {dtype}: heldout_MSE {before:.12g} -> {after:.12g}; parameter_changes={changes}; deterministic=True; replay_max_abs=0")


def mixed_model(dtype=torch.float32):
    torch.manual_seed(17)
    s = r.SigmoidMembership((-.2, .3), (-3., 4.), working_range=(-2., 2.), dtype=dtype)
    g = r.GaussianMembership((-.5,.5),(.5,.7))
    hidden = r.TransparentFuzzyBlock("hidden", [r.FuzzyVariable("x", s), r.FuzzyVariable("z", g)], r.generate_rule_base([2,2]), 2, epsilon=1e-6)
    stage = r.FuzzyStage("s", [r.ConnectedFuzzyBlock(hidden,[0,1])])
    b = r.GeneralizedBellMembership((.25,.75),(.2,.3),(2.,3.))
    sm = r.SigmoidMembership((.4,.6),(-7.,5.),working_range=(0.,1.),dtype=dtype)
    decision = r.SugenoDecisionLayer("decision", [r.FuzzyVariable("h", b),r.FuzzyVariable("h2",sm)], r.generate_rule_base([2,2]),1,epsilon=2e-5)
    return r.DeepFuzzyFeatureModel([stage], decision, input_dim=2).to(dtype)


@pytest.mark.parametrize("dtype", [torch.float32,torch.float64])
def test_mixed_native_model_and_custom_epsilon_roundtrip(dtype,tmp_path):
    model = mixed_model(dtype)
    x = torch.tensor([[-.5,.2],[1.1,-.3]],dtype=dtype)
    path=tmp_path/'mixed.pt'; r.save_model_bundle(model,path)
    loaded = r.load_model_bundle(path).model
    assert loaded.decision_layer.epsilon==2e-5 and loaded.stages[0].blocks[0].block.epsilon==1e-6
    assert all(torch.equal(v,loaded.state_dict()[k]) for k,v in model.state_dict().items())
    assert torch.equal(model(x),loaded(x))
    json_path=tmp_path/'config.json';r.save_model_config_json(model,json_path)
    config=r.load_model_config_json(json_path)
    restored=r.deserialize_model_config(config)
    assert isinstance(restored.stages[0].blocks[0].block.variables[0].membership,r.SigmoidMembership)
    assert restored.stages[0].blocks[0].block.variables[0].membership.centers.dtype==dtype


@pytest.mark.parametrize("case", ["missing_state", "wrong_shape", "wrong_dtype", "nan", "checksum", "no_checksum", "slope_config", "center_state", "range_state", "version", "schema", "kind", "bounds", "rule_gate"])
def test_corrupt_sigmoid_bundle_rejected(case,tmp_path):
    path=tmp_path/'m.pt';r.save_model_bundle(mixed_model(),path)
    payload=torch.load(path,weights_only=True)
    prefix="stages.0.blocks.0.block.variables.0.membership."
    state=payload["state_dict"]
    spec=payload["config"]["stages"][0]["blocks"][0]["variables"][0]["membership"]
    recalc=False
    if case=="missing_state": del state[prefix+'slopes']
    elif case=="wrong_shape": state[prefix+'slopes']=torch.ones(3)
    elif case=="wrong_dtype": state[prefix+'slopes']=state[prefix+'slopes'].double()
    elif case=="nan": state[prefix+'slopes'][0]=float('nan')
    elif case=="checksum": state["decision_layer.rule_bias"][0,0]+=1.
    elif case=="no_checksum": del payload['integrity_sha256']
    elif case=="slope_config": spec['slopes'][0]+=.3; recalc=True
    elif case=="center_state": state[prefix+'centers'][0]+=.4; recalc=True
    elif case=="range_state": state[prefix+'working_range'][0]-=.1; recalc=True
    elif case=="version": spec['version']=99; recalc=True
    elif case=="schema": payload['config']['sigmoid_schema_version']=99; recalc=True
    elif case=="kind": spec.clear(); spec.update(kind='gaussian',centers=[0.,1.],spreads=[1.,1.]); recalc=True
    elif case=="bounds": spec['working_range']=[1.,-1.]; recalc=True
    elif case=="rule_gate": payload['config']['decision_layer']['rule_base'][0]['gate_init']+=.5; recalc=True
    if recalc: payload['integrity_sha256']=_sigmoid_integrity(payload['config'], state)
    bad=tmp_path/'bad.pt';torch.save(payload,bad)
    with pytest.raises((ValueError,RuntimeError,KeyError)):
        r.load_model_bundle(bad)


def test_invalid_archive_and_unsafe_pickle(tmp_path):
    invalid=tmp_path/'bad.pt'; invalid.write_bytes(b'not a torch bundle')
    with pytest.raises(Exception): r.load_model_bundle(invalid)
    class Disallowed:
        def __reduce__(self): return (eval, ("1+1",))
    torch.save({'config':{},'state_dict':{},'metadata':Disallowed()},invalid)
    with pytest.raises(Exception,match='[Ww]eights only|[Uu]nsupported global|[Ww]eightsUnpickler'):
        r.load_model_bundle(invalid)


def test_legacy_factories_reject_sigmoid_without_train():
    from ruflex.toolbox import auto_variable
    from ruflex.sdk.project import Project
    from ruflex.ui.streamlit_app import _membership_editor_frame
    with pytest.raises(ValueError, match="TRAIN"):
        auto_variable('x',(-1.,1.),membership_kind='sigmoid')
    with pytest.raises(ValueError, match="TRAIN"):
        Project('test')._build_membership(kind=MembershipKind.SIGMOID,low=-1.,high=1.,term_count=3)
    v=VariableSpec('x',SigmoidMembershipSpec((0.,),(1.,),working_range=(-1.,1.)))
    with pytest.raises(ValueError, match="not support"):
        _membership_editor_frame(v)
