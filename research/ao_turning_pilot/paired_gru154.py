"""Compare issue-only, per-case future, and signed paired future supervision for XeSINE-Net."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import os

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np
import torch

import physical_gru153 as stage
from paired_operator154 import OPERATOR, PAIRS
from scan_start141 import MASK


HERE = stage.HERE
SEEDS = (14207, 14208, 14209)
ARMS = ("issue", "single", "pair")
PAIRS_PER_STEP = 4
EPS = 1.e-20


def weights(seed, held, mode):
    return HERE/f"paired_gru154_{seed}_L{held}_{mode}.pt"


def registered_batch(data, rows, rng):
    values = data["ratio"][rows, :, :16]
    # Same registered instruments and visit times on both members, independent white noise.
    measured = values*(1 + .0025*rng.standard_normal(values.shape))
    normal = (measured-data["mean"][:16])/data["sd"][:16]
    mask = np.broadcast_to(MASK[None,:,:,None], values.shape).copy()
    return (torch.from_numpy(np.where(mask, normal, 0.).astype(np.float32)), torch.from_numpy(mask),
            data["xy"][:16], data["common"][rows], data["context"][rows])


class FutureSupervision:
    def __init__(self, held, data):
        fold = json.loads(PAIRS.read_bytes())["folds"][f"L{held}"]
        with np.load(OPERATOR) as op:
            prefix = f"L{held}_"
            ids = op[prefix+"ids"].tolist()
            lookup = {cid:k for k,cid in enumerate(ids)}
            train_lookup = {cid:k for k,cid in enumerate(data["ids"].tolist())}
            self.train_row = np.asarray([train_lookup[cid] for cid in ids])
            pair_ids = [(r["a"], r["b"]) for r in fold["fit"]["pairs"]]
            self.pairs = np.array([(lookup[a],lookup[b]) for a,b in pair_ids])
            assert set(self.train_row[self.pairs].ravel()) <= set(data["fit"])
            # Selection rows are not retained by the minibatch sampler.
            self.operator = np.array(op[prefix+"row_operator"])
            self.jac = torch.as_tensor(op[prefix+"jac"], dtype=torch.float32)
            self.residual_offset = torch.as_tensor(op[prefix+"offset"][self.operator] - op[prefix+"target"],
                                                   dtype=torch.float32)
        zero = self.residual_offset[self.pairs]
        self.scale = dict(single=zero.square().mean().item(), pair=(zero[:,0]-zero[:,1]).square().mean().item())
        assert min(self.scale.values()) > EPS

    def normalized_loss(self, mode, z, pair):
        indices = pair.ravel()
        jac = self.jac[self.operator[indices]]
        error = self.residual_offset[indices] + torch.bmm(z[:,None,:],jac).squeeze(1)
        if mode == "pair":
            error = error[::2]-error[1::2]
        return error.square().mean() / self.scale[mode]


def train_job(job):
    seed,held = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(stage.DATA) as flux:
        data,*_ = stage.training_inputs(held,flux)
    metric = stage.FieldLoss(held,data,stage.source_labels())
    coordinate_scale = data["target"][data["fit"]].square().mean().item()
    future = FutureSupervision(held,data)
    main_rng = np.random.default_rng(stage.SEED)
    pair_rng = np.random.default_rng(15401)
    noise_rng = np.random.default_rng(15402)
    val_rng = np.random.default_rng(stage.SEED+1)
    val_rows = data["selection"]
    val = [stage.sample_batch(data,val_rows,count,val_rng)[0] for count in stage.COUNTS]
    models, optimizers, best, log = {}, {}, {}, []
    for mode in ARMS:
        torch.manual_seed(seed)
        models[mode] = stage.SpatialGRU()
        optimizers[mode] = torch.optim.AdamW(models[mode].parameters(),lr=.002,weight_decay=.001)
        best[mode] = dict(epoch=0, score=float("inf"))
    for mode in ARMS[1:]:
        assert all(torch.equal(w,models[mode].state_dict()[k]) for k,w in models["issue"].state_dict().items())
    draw_order = np.empty(0, dtype=int)
    for epoch in range(1,stage.EPOCHS+1):
        order = main_rng.permutation(data["fit"])
        for j, start in enumerate(range(0,len(order),stage.BATCH)):
            base_rows=order[start:start+stage.BATCH]
            count=stage.COUNTS[((epoch-1)*4+j)%len(stage.COUNTS)]
            base=stage.sample_batch(data,base_rows,count,main_rng)[0]
            if len(draw_order)<PAIRS_PER_STEP:
                draw_order=np.r_[draw_order,pair_rng.permutation(len(future.pairs))]
            picked,draw_order=draw_order[:PAIRS_PER_STEP],draw_order[PAIRS_PER_STEP:]
            pair=future.pairs[picked]
            rows=future.train_row[pair.ravel()]
            extra=registered_batch(data,rows,noise_rng)
            for mode,net in models.items():
                net.train()
                optimizer=optimizers[mode]
                optimizer.zero_grad(set_to_none=True)
                z_base,z_extra=net(*base),net(*extra)
                loss=metric.gain*(len(base_rows)*metric.mse(z_base,base_rows)+len(rows)*metric.mse(z_extra,rows))
                loss=loss/(len(base_rows)+len(rows))
                if mode != "issue":
                    loss=(loss+coordinate_scale*future.normalized_loss(mode,z_extra,pair))/2
                loss.backward()
                stage.clip_grad_norm_(net.parameters(),max_norm=1.,error_if_nonfinite=True)
                optimizer.step()
        if epoch==1 or epoch%stage.CHECK_EVERY==0:
            entry=dict(epoch=epoch)
            with torch.no_grad():
                for mode,net in models.items():
                    net.eval()
                    score=float(np.mean([metric.mse(net(*inputs),val_rows).item() for inputs in val]))
                    entry[mode]=score
                    if score < best[mode]["score"]:
                        path=weights(seed,held,mode)
                        staging=path.with_suffix(".partial")
                        torch.save(net.state_dict(),staging)
                        staging.replace(path)
                        best[mode]=dict(epoch=epoch,score=score)
            log.append(entry)
    for mode in ARMS:
        best[mode]["model_sha256"]=stage.digest(weights(seed,held,mode))
    print(f"seed {seed}, held {held}, epochs "+str([best[m]["epoch"] for m in ARMS]),flush=True)
    return dict(seed=seed,held=held,best=best,curve=log,scale=future.scale,issue_coordinate_scale=coordinate_scale,
                issue_field_multiplier=metric.gain,fit_pairs=len(future.pairs))


def load_nets():
    result={}
    for seed in SEEDS:
        for held in (0,1):
            for mode in ARMS:
                net=stage.SpatialGRU().eval()
                net.load_state_dict(torch.load(weights(seed,held,mode),map_location="cpu",weights_only=True))
                result[seed,held,mode]=net
    return result


@torch.inference_mode()
def evaluate():
    torch.set_num_threads(1)
    nets=load_nets()
    pairs=stage.read("match_public144.json")["group_disjoint_strict_pairs"]
    pair_cases={p[k] for p in pairs for k in ("a","b")}
    archive={r["case"]:r for r in stage.read("archive_window141.json")["cases"]}
    released=stage.read("flux_scores150.json")["cases"]
    with np.load(HERE/"flux_ridge150.npz") as f:
        sites,names=f["native_indices"],f["coordinates"]
    with np.load(stage.DATA) as f:
        ids=f["ids"].tolist()
        thermal,clock,hashes=f["region_flux"],f["time_h"],f["raw_sha256"]
    rows,spatial={},{}
    for record in released:
        cid=record["case"]
        row=archive[cid]
        held=row["layout"]
        i=ids.index(cid)
        assert hashes[i]==row["provenance"]["trajectory_sha256"]
        with np.load(stage.checked_path(cid)) as pack:
            np.testing.assert_array_equal(names,pack["assemblies"])
            np.testing.assert_allclose(clock[i],pack["history_time_h"],rtol=0,atol=1e-6)
            req=stage.request_for(row,pack,np.arange(13))
            truth=pack["reference"]
        req=stage.flux_request(req,stage.matched_noise(cid,thermal[i],sites,sites))
        eq=stage.physical_model(held).eq_ix[held,1].numpy()
        norm=np.sum(eq**2)
        move=truth[1:,1]-truth[:1,1]
        result=dict(case=cid,layout=held,group=row["group"],truth_change=stage.xe_components(move,norm).mean(axis=0).tolist(),
                    methods={})
        def contrast(v):
            change=(v[-1,1]-v[0,1]).reshape(29,157)
            return (change-change.mean(axis=-1,keepdims=True)).ravel()
        if cid in pair_cases:
            spatial[cid]=dict(truth=contrast(truth))
        for seed in SEEDS:
            for mode in ARMS:
                name=f"{seed}_{mode}"
                predicted=stage.candidate_fields(req,nets[seed,held,mode])
                err=stage.errors(predicted,truth)
                residual=predicted[1:,1]-predicted[:1,1]-move
                result["methods"][name]=dict(issue_ix_pct=err[0,:2].tolist(),future_Xe_pct=err[1:,1].mean().item(),
                    future_ixq_pct=err[1:].mean(axis=0).tolist(),h12_ixq_pct=err[-1].tolist(),
                    component_errors=stage.xe_components(residual,norm).mean(axis=0).tolist())
                if cid in pair_cases:
                    spatial[cid][name]=contrast(predicted)
        rows[cid]=result
    modes=list(next(iter(rows.values()))["methods"])
    summary=stage.summer(list(rows.values()),modes)
    groups=sorted({r["group"] for r in rows.values()})
    for mode in modes:
        for key in ("future_ixq_pct","h12_ixq_pct"):
            summary[mode][key]=np.mean([np.mean([row["methods"][mode][key] for row in rows.values() if row["group"]==g],
                                       axis=0) for g in groups],axis=0).tolist()
    pair_scores=[]
    for p in pairs:
        a,b=p["a"],p["b"]
        target=spatial[a]["truth"]-spatial[b]["truth"]
        scores={}
        for mode in modes:
            guess=spatial[a][mode]-spatial[b][mode]
            scores[mode]=dict(error_pct=100*np.linalg.norm(guess-target)/np.linalg.norm(target),
                amplitude_pct=100*np.linalg.norm(guess)/np.linalg.norm(target),
                cosine=np.dot(guess,target)/(np.linalg.norm(guess)*np.linalg.norm(target)))
        pair_scores.append(dict(a=a,b=b,scores=scores))
    for mode in modes:
        summary[mode]["within_pair_median_pct"]=np.median([r["scores"][mode]["error_pct"] for r in pair_scores]).item()
    return dict(summary=summary,seven_pairs=pair_scores,cases=list(rows.values()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    jobs=[(s,h) for s in SEEDS for h in (0,1)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fits=list(pool.map(train_job,jobs))
    score=evaluate()
    sources=[Path(__file__),OPERATOR,PAIRS,HERE/"paired_operator154.json",HERE/"physical_gru153.py",
             HERE/"flux_scores150.json",HERE/"physical_gru153_seeds.json",HERE/"match_public144.json"]
    obj=dict(protocol="Frozen experimental design. All arms use the same initialization, regular schedule with "
        "16 independently augmented base cases plus the same four matched fit pairs (eight cases) per step. "
        "Extra members use the registered phase-zero scan with independent 0.25% noise. Same 600 AdamW steps, "
        "same five independent validation views, all checkpoints ranked on native issue I/Xe field loss. "
        "Every member gets native issue-field supervision. Single and pair additionally receive the same "
        "12-hour within-layer Xe increment fields via their loading-specific affine first-order rollout. "
        "Auxiliary target is either each trajectory or its signed difference against its assigned mate. "
        "The issue and auxiliary losses have equal weight at zero coefficients using fit-only scales. "
        "All forecasts and scores use the nonlinear physical rollout. Three initializations are repeats on "
        "the same 52 windows (16 history groups, 7 locked pairs). No evaluation pair selected a weight or epoch.",
        fits=fits,**score,source_sha256={p.name:stage.digest(p) for p in sources})
    output=HERE/"paired_gru154.json"
    temp=output.with_suffix(".partial")
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")
    temp.replace(output)
    print(json.dumps({k:v["within_pair_median_pct"] for k,v in score["summary"].items()}),flush=True)


if __name__=="__main__":
    main()
