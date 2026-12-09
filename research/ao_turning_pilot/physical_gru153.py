"""Paired loss ablation: release-150 GRUs trained on coordinates or decoded native fields."""
import argparse
import inspect
import io
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from train_observer142 import (BATCH, CHECK_EVERY, COUNTS, EPOCHS, SEED, SpatialGRU,
                               clip_grad_norm_, sample_batch)
from fit_flux150 import DATA, HERE, SEQUENCE, training_inputs
from channel_choice137 import digest
from acceptance147 import errors, read, request_for
from contrast144 import checked_path, decompose
from flux_scores150 import fields, flux_request, matched_noise
from flux_skill152 import xe_components
from forecast150 import FLUX_KEY, spatial_parameters
from persistence148 import physical_from_start
from runtime147 import physical_model, public_history, spatial_inventory


LABELS = HERE / "physical_gru153_training_ix.npz"


def archive_labels(ids):
    """Executed against existing DONJON files; no model run or remote write."""
    from hashlib import sha256
    root = Path("/home/researcher/rep900_database95_physical_r3")
    manifest = json.loads((root/"manifest.json").read_bytes())
    rows = {r["id"]:r for r in manifest["cases"]}
    inventories, clocks, hashes = [], [], []
    for cid in ids:
        raw = (root/"exports"/cid/"trajectory.npz").read_bytes()
        with np.load(io.BytesIO(raw), allow_pickle=False) as arr:
            anchor = rows[cid]["anchor_h"]
            slots = np.flatnonzero(np.isclose(arr["time_h"], anchor, rtol=0, atol=1e-8))
            assert len(slots)
            inventories.append(arr["ix"][slots[-1]])
            clocks.append(float(arr["time_h"][slots[-1]]))
            hashes.append(sha256(raw).hexdigest())
    out = io.BytesIO()
    np.savez_compressed(out, ids=ids, ix=inventories, clocks=clocks, hashes=hashes)
    return out.getvalue()


def source_labels():
    ids = set()
    for held in (0, 1):
        with np.load(SEQUENCE/f"L{held}"/"training_data.npz") as src:
            rows = np.r_[src["fit"], src["selection"]]
            assert held not in src["layout"][rows]
            ids.update(src["ids"][rows].tolist())
    ids = sorted(ids)
    assert len(ids) == 120
    if not LABELS.is_file():
        code = "import io, json, sys\nfrom pathlib import Path\nimport numpy as np\n" + inspect.getsource(archive_labels)
        code += "\nsys.stdout.buffer.write(archive_labels(" + repr(ids) + "))\n"
        out = subprocess.run(["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=8","grid","python3 -"],
                             input=code.encode(), check=True, stdout=subprocess.PIPE)
        temp = LABELS.with_suffix(".partial")
        temp.write_bytes(out.stdout)
        temp.replace(LABELS)
    with np.load(LABELS) as labels, np.load(DATA) as flux:
        np.testing.assert_array_equal(labels["ids"], ids)
        idx = [flux["ids"].tolist().index(cid) for cid in ids]
        np.testing.assert_array_equal(labels["hashes"], flux["raw_sha256"][idx])
        np.testing.assert_allclose(labels["clocks"],flux["time_h"][idx,-1],rtol=0,atol=1e-8)
        assert labels["ix"].shape == (120, 2, 4553) and np.all(labels["ix"] > 0)
        return dict(zip(ids, labels["ix"], strict=True))


class FieldLoss:
    """Differentiate the released exponential POD decoder against native issue fields."""

    def __init__(self, held, data, labels):
        ids = data["ids"].tolist()
        layout = np.array([int(cid.rsplit("L",1)[1]) for cid in ids])
        assert held not in layout
        raw = np.stack([labels[cid] for cid in ids])
        with np.load(SEQUENCE/f"L{held}"/"artifacts.npz") as art:
            eq = art["eq_ix"][layout]
            basis = art["basis_ix"]
            scale = art["coef_scale"]
        z = np.einsum("nsx,sxk->nsk", np.log(raw / eq), basis).reshape(-1, 12) / scale
        np.testing.assert_allclose(z, data["target"].numpy(), atol=1e-5, rtol=2e-6)
        # Divide first in float64 to preserve the small-valued physical inventories in float32.
        rms = np.sqrt(np.mean(raw**2, axis=-1, keepdims=True))
        self.eq = torch.as_tensor(eq/rms, dtype=torch.float32)
        self.target = torch.as_tensor(raw/rms, dtype=torch.float32)
        self.basis = torch.as_tensor(basis*scale.reshape(2,1,6),dtype=torch.float32)
        fit = data["fit"]
        zero = torch.zeros((len(fit),12))
        self.gain = data["target"][fit].square().mean().item() / self.mse(zero, fit).item()

    def mse(self, coeff, rows):
        log_ratio = torch.einsum("bsk,sxk->bsx",coeff.reshape(-1,2,6),self.basis)
        return (self.eq[rows]*torch.exp(log_ratio) - self.target[rows]).square().mean()


def path_for(mode, held):
    return HERE/f"physical_gru153_{mode}_L{held}.pt"


def fit_branch(mode, held, data, metric):
    torch.manual_seed(SEED)
    net = SpatialGRU()
    rng = np.random.default_rng(SEED)
    validation_rng = np.random.default_rng(SEED+1)
    rows = data["selection"]
    val = [sample_batch(data, rows, count, validation_rng) for count in COUNTS]
    optimizer = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    curve = []
    best = float("inf")
    best_state = None
    old = read("flux_fit150.json")["folds"][f"L{held}"]["gru"]
    old_state = spatial_parameters(held)[0].state_dict() if mode == "coordinate" else None
    checkpoint_difference = None
    for epoch in range(1,EPOCHS+1):
        order = rng.permutation(data["fit"])
        net.train()
        for j, start in enumerate(range(0,len(order),BATCH)):
            batch = order[start:start+BATCH]
            count = COUNTS[((epoch-1)*4+j)%len(COUNTS)]
            sample, target = sample_batch(data,batch,count,rng)
            optimizer.zero_grad(set_to_none=True)
            z = net(*sample)
            loss = (z-target).square().mean() if mode=="coordinate" else metric.gain*metric.mse(z,batch)
            loss.backward()
            clip_grad_norm_(net.parameters(),max_norm=1.,error_if_nonfinite=True)
            optimizer.step()
        if epoch==1 or epoch%CHECK_EVERY==0:
            with torch.no_grad():
                net.eval()
                out = [net(*inputs) for inputs,_ in val]
                phys = np.mean([metric.mse(z,rows).item() for z in out]).item()
                coords = np.mean([(z-t).square().mean().item() for z,(_,t) in zip(out,val)]).item()
            curve.append(dict(epoch=epoch,native_rel_mse=phys,coordinate_mse=coords))
            if phys<best:
                best = phys
                best_epoch = epoch
                best_state = {k:t.detach().clone() for k,t in net.state_dict().items()}
        if old_state is not None and epoch == old["best_epoch"]:
            checkpoint_difference = max((t-old_state[k]).abs().max().item() for k,t in net.state_dict().items())
    if old_state is not None:
        assert checkpoint_difference is not None and checkpoint_difference < 2e-6, checkpoint_difference
    p = path_for(mode,held)
    tmp = p.with_suffix(".partial")
    torch.save(best_state,tmp)
    tmp.replace(p)
    print(f"L{held} {mode} best {best_epoch} loss {best:.8g} old weight delta {checkpoint_difference}",flush=True)
    return dict(best_epoch=best_epoch, selections=curve, best_native_rel_mse=best,
                release150_coordinate_checkpoint_max_abs=checkpoint_difference,
                loss_gradient_scale=metric.gain if mode=="physical" else 1., weight_sha256=digest(p))


def train():
    labels = source_labels()
    records = {}
    with np.load(DATA) as flux:
        for held in (0,1):
            data,*unused=training_inputs(held,flux)
            criterion = FieldLoss(held,data,labels)
            records[f"L{held}"] = dict(fit=data["ids"][data["fit"]].tolist(),
                selection=data["ids"][data["selection"]].tolist(),
                **{m:fit_branch(m,held,data,criterion) for m in ("coordinate","physical")})
    return records


def candidate_fields(request, net):
    layout = request["layout"]
    model = physical_model(layout)
    original = request["history"]
    common = public_history(original)
    history = dict(original)
    history[FLUX_KEY] = original[FLUX_KEY] / common[2][:,None,None]
    scale = spatial_parameters(layout)[1]
    state, counts = spatial_inventory(layout,model,history,common,reading_key=FLUX_KEY,
                                      calibration=lambda _: (net,scale))
    assert counts.sum()==276
    return physical_from_start(request,state)


@torch.inference_mode()
def evaluate():
    modes=("coordinate","physical","release_gru","release_ridge")
    nets = {}
    for mode in modes[:2]:
        for held in (0,1):
            net=SpatialGRU().eval()
            net.load_state_dict(torch.load(path_for(mode,held),map_location="cpu",weights_only=True))
            nets[mode,held]=net
    archive = {r["case"]:r for r in read("archive_window141.json")["cases"]}
    released = {r["case"]:r for r in read("flux_scores150.json")["cases"]}
    pairs=read("match_public144.json")["group_disjoint_strict_pairs"]
    pair_ids={r[k] for r in pairs for k in ("a","b")}
    with np.load(HERE/"flux_ridge150.npz") as f:
        sites,names=f["native_indices"],f["coordinates"]
    with np.load(DATA) as f:
        records=f["ids"].tolist()
        thermal,clock,hashes = f["region_flux"],f["time_h"],f["raw_sha256"]
    cases, paired_maps = [], {}
    for cid, published in released.items():
        index=records.index(cid)
        row=archive[cid]
        held=row["layout"]
        assert row["provenance"]["trajectory_sha256"] == hashes[index]
        with np.load(checked_path(cid)) as pack:
            np.testing.assert_array_equal(pack["assemblies"],names)
            np.testing.assert_allclose(pack["history_time_h"],clock[index],atol=1e-6,rtol=0)
            req=request_for(row,pack,np.arange(13))
            truth=pack["reference"]
        req=flux_request(req,matched_noise(cid,thermal[index],sites,sites))
        eq=physical_model(held).eq_ix[held,1].numpy()
        refmove=truth[1:,1]-truth[:1,1]
        scale=np.sum(eq**2)
        den=xe_components(refmove,scale).mean(axis=0)
        info={}
        forecasts={m:candidate_fields(req,nets[m,held]) for m in modes[:2]}
        forecasts["release_gru"]=fields(req,{"physics_only":True})
        forecasts["release_ridge"]=fields(req,{"fixed_scan_ridge":True})
        for key,p in forecasts.items():
            err=errors(p,truth)
            if key.startswith("release"):
                oldmode = "flux_physical" if key=="release_gru" else "flux_ridge_physical"
                expected=published["hourly"][oldmode]["Xe_pct"]
                np.testing.assert_allclose(err[1:,1].mean(),expected,rtol=0,atol=2e-10)
            resid=p[1:,1]-p[:1,1]-refmove
            info[key]=dict(issue_ix_pct=err[0,:2].tolist(),future_Xe_pct=err[1:,1].mean().item(),
                           component_errors=xe_components(resid,scale).mean(axis=0).tolist())
        cases.append(dict(case=cid,group=row["group"],layout=held,truth_change=den.tolist(),methods=info))
        if cid in pair_ids:
            paired_maps[cid] = {k:v[:,1].copy() for k,v in dict(truth=truth,**forecasts).items()}
    agg=summer(cases,modes)
    paired=[]
    for pair in pairs:
        aa,bb=pair["a"],pair["b"]
        moves={k:decompose(arr-paired_maps[bb][k])["within_layer_evolution"][-1]
               for k,arr in paired_maps[aa].items()}
        ref=moves.pop("truth")
        paired.append(dict(a=aa,b=bb,error_pct_of_signal={k:(100*np.linalg.norm(v-ref)/np.linalg.norm(ref)).item()
                                                                for k,v in moves.items()}))
    for key,k in [("release_gru","flux_gru_phys"),("release_ridge","flux_ridge_phys")]:
        old=read("flux_pairs152.json")["pairs"]
        np.testing.assert_allclose([r["error_pct_of_signal"][key] for r in paired],
            [r["views"]["within_layer_evolution"]["methods"][k]["error_pct_of_signal"] for r in old],
            rtol=0,atol=2e-7)
    med={k:float(np.median([r["error_pct_of_signal"][k] for r in paired])) for k in modes}
    comparison = paired_uncertainty(cases,paired)
    return dict(group_equal=agg,seven_pairs_median_pct=med,seven_pairs=paired,cases=cases,
                paired_physical_minus_coordinate=comparison)


def paired_uncertainty(rows, pairs):
    """Percentile intervals resample the 16 histories together across both arms."""
    groups = sorted({r["group"] for r in rows})
    draw = np.random.default_rng(153).multinomial(len(groups), [1/len(groups)]*len(groups), 20000)
    draw = draw / len(groups)
    delta = []
    for group in groups:
        by_method = []
        for mode in ("coordinate", "physical"):
            vectors = [r["methods"][mode]["issue_ix_pct"] + [r["methods"][mode]["future_Xe_pct"]]
                       for r in rows if r["group"] == group]
            by_method.append(np.mean(vectors, axis=0))
        delta.append(by_method[1] - by_method[0])
    delta = np.array(delta)
    lo,hi = np.percentile(draw@delta, [2.5,97.5], axis=0)
    pair_delta = np.array([r["error_pct_of_signal"]["physical"]-r["error_pct_of_signal"]["coordinate"]
                           for r in pairs])
    return dict(order=["issue_I_pct","issue_Xe_pct","future_Xe_pct"],unit="percentage points",
                mean=delta.mean(axis=0).tolist(),low95=lo.tolist(),high95=hi.tolist(),
                physical_wins_of_16=np.sum(delta<0,axis=0).tolist(),
                physical_wins_of_7=int(np.sum(pair_delta<0)),seven_pairs_median_delta_pp=float(np.median(pair_delta)))


def summer(rows,modes):
    groups=sorted({r["group"] for r in rows})
    assert len(rows)==52 and len(groups)==16
    def groupmean(pick):
        return np.array([np.mean([pick(r) for r in rows if r["group"]==g],axis=0) for g in groups])
    denominator=groupmean(lambda r:r["truth_change"]).mean(axis=0)
    results={}
    for m in modes:
        issue=groupmean(lambda r:r["methods"][m]["issue_ix_pct"])
        future=groupmean(lambda r:r["methods"][m]["future_Xe_pct"])
        component=groupmean(lambda r:r["methods"][m]["component_errors"]).mean(axis=0)
        results[m]=dict(issue_ix_pct=issue.mean(axis=0).tolist(),future_Xe_pct=float(future.mean()),
                        future_by_group=dict(zip(groups,future.tolist())),
                        change_nrmse_pct_mean_axial_within=(100*np.sqrt(component/denominator)).tolist())
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-only",action="store_true")
    args=parser.parse_args()
    if args.labels_only:
        source_labels()
        return
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    fits=train()
    torch.set_num_threads(1)
    results=evaluate()
    output=dict(protocol="64 fit and 16 selection trajectories per held-loading fold, from 16 and 4 disjoint "
        "history groups respectively. One fixed initialization, identical archived "
        "spatial GRU, batches, corruption, AdamW and 150 epochs per arm. The physical loss is the mean of "
        "the squared relative native issue-field errors of I and Xe separately, differentiated through "
        "the exponential release decoder; a positive scalar matches the coordinate loss at zero output "
        "on fitting data. Both arms select the minimum native relative MSE on the same 5 fixed views "
        "of the selection histories. Future labels are accessed only after fitting. 52 retrospective "
        "windows; 16 history groups. Sampling uncertainty is conditional on this panel and single seed.",
        seed=SEED,epochs=EPOCHS,training_labels_sha256=digest(LABELS),fits=fits,**results,
        script_sha256=digest(Path(__file__)))
    dest=HERE/"physical_gru153.json"
    temp=dest.with_suffix(".partial")
    temp.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")
    temp.replace(dest)
    print(json.dumps(results["group_equal"]),flush=True)


if __name__ == "__main__":
    main()
