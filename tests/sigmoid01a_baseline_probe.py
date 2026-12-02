"""Run exactly this probe separately with baseline and candidate PYTHONPATH.

No product training or historical dataset access. `--replay` loads a bundle
written by the baseline process and emits the actual replay predictions.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch
import ruanfis as r
from ruflex.core import GaussianMembershipSpec, GeneralizedBellMembershipSpec
from ruflex.core.membership import membership_from_dict


def plain(v):
    return v.detach().cpu().tolist() if isinstance(v, torch.Tensor) else v


def fixture():
    torch.manual_seed(20261201)
    g = r.GaussianMembership((.2, -.3, .6), (.75,.65,.9), ("one","two","three"))
    b = r.GeneralizedBellMembership((.4,-.1,.5), (.65,.85,.7),(1.5,2.2,3.), ("a","b","c"))
    return g,b


def regularizers(module):
    return {name: getattr(r,name)(module, **kwargs) for name,kwargs in [
        ("membership_center_order_penalty", {"min_gap":.2}),
        ("membership_overlap_penalty", {"max_overlap":.05,"num_points":71}),
        ("membership_coverage_penalty", {"min_coverage":.95,"num_points":71}),
        ("rule_sparsity_penalty", {}), ("weighted_rule_length_penalty", {}),
        ("concept_orthogonality_penalty", {}),("concept_binarization_penalty", {})]}


def probe(out, replay=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x = torch.linspace(-2.,2.,31)
    result = {"memberships":{}}
    for dtype in (torch.float32,torch.float64):
        for m in fixture():
            m = m.to(dtype)
            xx=x.to(dtype).clone().requires_grad_()
            forward=m(xx)
            penalty=regularizers(m)
            total=(forward*torch.linspace(.2,1.,forward.numel(),dtype=dtype).reshape_as(forward)).sum()+sum(penalty.values())
            gradients=torch.autograd.grad(total, (xx,*m.parameters()))
            result["memberships"][f"{type(m).__name__}_{dtype}"]={"forward":plain(forward),"regularizers":{k:plain(v) for k,v in penalty.items()},"gradients":[plain(v) for v in gradients],"state":{k:plain(v) for k,v in m.state_dict().items()}}
    specs=[GaussianMembershipSpec((.2,-.3,.6),(.75,.65,.9)),GeneralizedBellMembershipSpec((.4,-.1,.5),(.65,.85,.7),(1.5,2.2,3.))]
    result["numpy_specs"]=[{"config":s.to_dict(),"values":s.evaluate(x.numpy()).tolist(),"restored_values":membership_from_dict(s.to_dict()).evaluate(x.numpy()).tolist()} for s in specs]
    g,b=fixture()
    block=r.TransparentFuzzyBlock("hidden",[r.FuzzyVariable("x",g),r.FuzzyVariable("z",b)],r.generate_rule_base([3,3],max_rule_arity=2),2)
    stage=r.FuzzyStage("stage",[r.ConnectedFuzzyBlock(block,[0,1])])
    decision=r.SugenoDecisionLayer("decision",[r.FuzzyVariable("h0",r.GaussianMembership((.25,.75),(.3,.3))),r.FuzzyVariable("h1",r.GeneralizedBellMembership((.25,.75),(.4,.4),(2.,2.)))],r.generate_rule_base([2,2]),1)
    model=r.DeepFuzzyFeatureModel([stage],decision,input_dim=2)
    inputs=torch.stack((x,torch.cos(x)),dim=1)
    targets=(.5*x+torch.sin(x))[:,None]
    result["model_before"]={"predictions":plain(model(inputs)),"regularizers":{k:plain(v) for k,v in regularizers(model).items()}}
    trainer=r.FuzzyTrainer(model,r.TrainingConfig(task_type="regression",max_epochs=12,learning_rate=.025,batch_size=8,patience=None,device="cpu",membership_order_weight=.01,membership_min_gap=.2,membership_overlap_weight=.01,membership_max_overlap=.05,membership_coverage_weight=.01,membership_min_coverage=.95,rule_sparsity_weight=.001,rule_length_weight=.001,concept_orthogonality_weight=.001,concept_binarization_weight=.001))
    fit=trainer.fit(inputs,targets)
    preds,trace=model.forward_with_trace(inputs)
    result["model_after"]={"predictions":plain(preds),"config":r.serialize_model_config(model),"state":{k:plain(v) for k,v in model.state_dict().items()},"history":dataclasses.asdict(fit),"regularizers":{k:plain(v) for k,v in regularizers(model).items()},"decision_raw":plain(trace.decision_trace.raw_rule_weights)}
    out.mkdir(parents=True,exist_ok=True)
    bundle=out/"legacy.pt"
    r.save_model_bundle(model,bundle,{"probe":"synthetic_gaussian_bell"})
    reload=r.load_model_bundle(bundle,map_location="cpu")
    assert torch.equal(model(inputs),reload.model(inputs))
    result["own_replay"]=plain(reload.model(inputs))
    (out/"probe.json").write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False),encoding="utf-8")
    if replay is not None:
        old=r.load_model_bundle(replay,map_location="cpu")
        (out/"baseline_replay.json").write_text(json.dumps({"predictions":plain(old.model(inputs)),"config":old.config,"state":{k:plain(v) for k,v in old.model.state_dict().items()}},sort_keys=True,indent=2,allow_nan=False),encoding="utf-8")
    print(f"Loaded ruanfis from {r.__file__}; probe {out}")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("output",type=Path);parser.add_argument("--replay",type=Path)
    args=parser.parse_args();probe(args.output,args.replay)
