"""Equal-budget continuation of the bounded XeSINE likelihood on paired scans.

Run data196.py first, then this script (default: fit all members and evaluate).
--fit-seed and --evaluate support separate processes and restartable jobs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "publication195"))
import sensitivity_training195 as old
from observer188 import Observer, posterior, robust_start
import numpy as np
from scipy.linalg import solve_triangular
import torch
from torch import nn

CACHE = HERE / "cache196"
MODELS = HERE / "models"
LEARNED = ("XeSINE", "XeSINE-white", "TempXeSINE-Real", "TempXeSINE-Sham", "LagDiff-Fixed")
LINEAR = ("diagonal_R", "residual_R")
SEEDS = old.SEEDS
N_PARAMS = 11930
EPOCHS = 70
DEPTH = 6  # A registered path is visited every 1.5 hours within the 8-hour window.
INIT_LOCK = Lock()


def fixed_seed(value):
    return int.from_bytes(sha256(value.encode()).digest()[:8], "little")


def path_features(frame, site, band, flux, load, valid, sham, identity):
    """Partition the visible tokens into disjoint causal chains; use actual predecessors for differences."""
    n = len(frame)
    valid_ids = np.flatnonzero(valid)
    if not np.isfinite(flux[valid]).all():
        raise ValueError("Non-finite visible flux")
    pred = np.full(n, -1)
    last = {}
    strata = {}
    for i in valid_ids[np.argsort(frame[valid_ids], kind="stable")]:
        key = (site[i], band[i])
        j = last.get(key, -1)
        if j >= 0:
            if frame[i] <= frame[j]:
                raise ValueError("Duplicate or noncausal reading")
            pred[i] = j
            strata.setdefault((frame[i], band[i], frame[i]-frame[j]), []).append(i)
        last[key] = i
    eligible = changed = 0
    if sham:
        rng = np.random.default_rng(fixed_seed(identity))
        for children in strata.values():
            if len(children) > 1:
                perm = rng.permutation(children)
                pred[perm] = pred[np.roll(perm, 1)]
                eligible += len(perm)
                changed += int(np.count_nonzero(site[pred[perm]] != site[perm]))
    if changed != eligible:
        raise ValueError("Sham must derange all swappable paths")
    linked = np.flatnonzero(pred >= 0)
    if np.unique(pred[linked]).size != len(linked) or np.any(band[linked] != band[pred[linked]]):
        raise ValueError("A predecessor was duplicated or crossed a band")
    features = np.zeros((n, 4), np.float32)
    features[valid, 0] = flux[valid]
    features[linked, 1] = flux[linked] - flux[pred[linked]]
    features[linked, 2] = .5 * (frame[linked] - frame[pred[linked]])
    features[linked, 3] = load[linked] - load[pred[linked]]
    packed = np.zeros((48, DEPTH, 4), dtype=np.float32)
    inverse = np.zeros(n, np.int64)
    chain, level, count = np.zeros(n, int), np.zeros(n, int), 0
    for i in valid_ids[np.argsort(frame[valid_ids], kind="stable")]:
        if pred[i] == -1:
            chain[i], count = count, count + 1
        else:
            chain[i], level[i] = chain[pred[i]], level[pred[i]] + 1
        packed[chain[i], level[i]] = features[i]
        inverse[i] = chain[i] * DEPTH + level[i]
    return packed, inverse, features, (len(linked), changed)


class TemporalObserver(Observer):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.latent.linear1 = nn.Linear(24, 39)
        self.latent.linear2 = nn.Linear(39, 24)
        if arm == "LagDiff-Fixed":
            self.lag = nn.Sequential(nn.Linear(4, 9), nn.SiLU(), nn.Linear(9, 12, bias=False),
                                     nn.SiLU(), nn.Linear(12, 24, bias=False))
            nn.init.zeros_(self.lag[-1].weight)
        else:
            self.cell = nn.GRUCell(4, 7)
            self.project = nn.Linear(7, 24, bias=False)
            nn.init.zeros_(self.project.weight)

    def forward(self, jac, residual, position, valid, robust, history):
        z0, q0, innovation = robust
        extra = torch.stack((residual.asinh(), innovation.asinh(), q0, residual.abs().asinh()), -1)
        sample = torch.cat((position, jac.asinh(), extra), -1)
        tokens = self.tokens(sample.masked_fill(~valid[..., None], 0.))
        if self.arm == "LagDiff-Fixed":
            offset = self.lag(history)
        else:
            packed, inv = history
            batch, paths, depth, _ = packed.shape
            h = packed.new_zeros((batch * paths, 7))
            states = []
            for current in packed.unbind(dim=2):
                h = self.cell(current.reshape(-1, 4), h)
                states.append(h)
            states = torch.stack(states, 1).reshape(batch, paths * depth, 7)
            offset = self.project(states.gather(1, inv[..., None].expand(-1, -1, 7)))
        tokens = tokens + offset.masked_fill(~valid[..., None], 0.)
        modes = self.mode + self.state(z0.asinh().unsqueeze(-1))
        update = self.encode(modes, tokens, tokens, key_padding_mask=~valid, need_weights=False)[0]
        modes = self.latent(modes + update)
        context = self.decode(tokens, modes, modes, need_weights=False)[0]
        adjust = self.readout(torch.cat((tokens, context), -1))
        precision = q0 * torch.exp(2. * adjust[..., 0].tanh())
        bias = 2.5 * adjust[..., 1].tanh()
        return posterior(jac, residual - bias, precision), precision, bias


def new_model(arm, seed, initial=None):
    torch.manual_seed(seed)
    net = TemporalObserver(arm) if arm in LEARNED[2:] else Observer()
    assert sum(p.numel() for p in net.parameters()) == N_PARAMS
    if initial is not None:
        state = net.state_dict()
        for key, param in initial.items():
            if state[key].shape != param.shape:
                if key not in ("latent.linear1.weight", "latent.linear1.bias", "latent.linear2.weight"):
                    raise ValueError(key)
                param = param[tuple(slice(0, n) for n in state[key].shape)]
            state[key] = param
        net.load_state_dict(state)
    return net


def initial_state(seed):
    if seed in SEEDS[:2]:
        path, _ = old.weights_194()
        return torch.load(path, weights_only=True)[SEEDS.index(seed)]
    path = old.RUN / "models" / f"anchored_attention__{seed}__initial.pt"
    if old.hash_file(path) != old.read_json(path.with_suffix(".json"))["sha256"]:
        raise ValueError("Initial checkpoint differs from Stage 195 receipt")
    return torch.load(path, weights_only=True)


def prepare(a):
    """Precompute all parameter-independent transforms; never whiten a masked zero."""
    fields = {key: a[key] for key in ("jac","residual","sigma","valid","observed_offset","position",
                                      "R","diagonal_R","mean","log_flux","load","frame","band","site")}
    results = []
    views = a["conditions"]
    case = str(a["case"])
    for v, name in enumerate(views):
        get = lambda key: fields[key][v]
        valid = get("valid").astype(bool)
        j = get("jac")
        r = get("residual") + get("observed_offset") / get("sigma")
        jf, rf = j[valid], r[valid] - fields["mean"][valid]
        chol = np.linalg.cholesky(fields["R"][np.ix_(valid,valid)])
        white = solve_triangular(chol, np.column_stack((jf,rf)), lower=True)
        jw, rw = np.zeros_like(j), np.zeros_like(r)
        jw[valid], rw[valid] = white[:,:-1], white[:,-1]
        diag = np.sqrt(fields["diagonal_R"][valid])
        jd, rd = jf / diag[:,None], rf / diag
        def linear(x,y):
            return np.linalg.solve(np.eye(12) + x.T @ x, x.T @ y)
        val = dict(j=j,r=np.where(valid,r,0),w_j=jw,w_r=rw,pos=get("position"),valid=valid,
                   residual_R=linear(white[:,:-1],white[:,-1]), diagonal_R=linear(jd,rd))
        for tag, is_sham in (("real",False), ("sham",True)):
            pack, inv, lag, edges = path_features(fields["frame"],fields["site"],fields["band"],
                get("log_flux"),fields["load"],valid,is_sham,f"{case}/{name}/196")
            val[tag+"_pack"], val[tag+"_inv"], val[tag+"_edges"] = pack, inv, np.array(edges)
            if not is_sham:
                val["lag"] = lag
        for key in ("gram","projection","constant","ax_jac","ax_target"):
            if key in a:
                val[key] = a[key][v]
        results.append(val)
    return results


def stack(rows):
    result = {}
    for k in rows[0]:
        a = np.stack([r[k] for r in rows])
        result[k] = torch.from_numpy(a.astype(np.float32) if a.dtype.kind == "f" else a)
    for prefix in ("","w_"):
        z,q,u = robust_start(result[prefix+"j"],result[prefix+"r"],result["valid"])
        for k,t in zip(("z","q","u"),(z,q,u),strict=True):
            result[prefix+k]=t
    return result


def predict(net, arm, rows, ids):
    p = "w_" if arm == "XeSINE-white" else ""
    args = (rows[p+"j"][ids],rows[p+"r"][ids],rows["pos"][ids],rows["valid"][ids],
            tuple(rows[p+k][ids] for k in ("z","q","u")))
    if arm in LEARNED[:2]:
        return net(*args)
    tag = "real" if arm == "TempXeSINE-Real" else "sham"
    history = rows["lag"][ids] if arm == "LagDiff-Fixed" else (rows[tag+"_pack"][ids],rows[tag+"_inv"][ids])
    return net(*args, history)


def signature():
    return old.canonical_digest([old.hash_file(Path(__file__)), old.read_json(CACHE / "READY_train.json"),
                                 LEARNED, EPOCHS, list(SEEDS)])


def model_file(arm, seed):
    return MODELS / f"{arm}_{seed}.pt"


def training_table():
    listing = old.read_json(CACHE / "train.json")
    cases = listing["files"]
    assert len(cases) == 44
    records = []
    for case in cases:
        with np.load(CACHE / case, allow_pickle=False) as a:
            assert str(a["fingerprint"]) == listing["fingerprint"]
            records.extend(prepare(a))
    count = len(records) // len(cases)
    assert count == 9
    rows = stack(records)
    return rows,count,cases


def fit_seed(seed, training=None):
    MODELS.mkdir(exist_ok=True)
    ident = signature()
    rows,count,cases = training if training is not None else training_table()
    norm = rows["constant"].mean().clamp_min(1e-12)
    ax_norm = rows["ax_target"].square().mean(0).clamp_min(1e-8)
    initial = initial_state(seed)
    for arm in LEARNED:
        path = model_file(arm,seed)
        if old.load_state_record(path, ident):
            continue
        with INIT_LOCK:
            net = new_model(arm,seed,initial)
        opt = torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.03)
        epochs = []
        started = perf_counter()
        rng = np.random.default_rng(seed)
        for _ in range(EPOCHS):
            selected = rng.integers(0,count,len(cases)) + np.arange(len(cases))*count
            losses = []
            for idx in np.array_split(rng.permutation(selected), 4):
                z, _, bias = predict(net, arm, rows, idx)
                mv = lambda matrix: (rows[matrix][idx] @ z.unsqueeze(-1)).squeeze(-1)
                field = (z * (mv("gram") - 2*rows["projection"][idx])).sum(-1) + rows["constant"][idx]
                axial = (mv("ax_jac") - rows["ax_target"][idx]).square() / ax_norm
                loss = .5 * field.mean()/norm + .5*axial.mean() + .025*z.square().mean() + .02*bias.square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.detach().item())
            epochs.append(float(np.mean(losses)))
        receipt = dict(fingerprint=ident, seed=seed, arm=arm, parameters=N_PARAMS, epochs=EPOCHS,
                       epochs_loss=epochs, seconds=perf_counter()-started, sham_edges=rows["sham_edges"].sum(0).tolist())
        old.save_state(path,net,receipt)
        print(f"Fitted {arm} seed {seed} in {receipt['seconds']:.1f}s", flush=True)


def load_members():
    members = {}
    for arm in LEARNED:
        group = {}
        for seed in SEEDS:
            path = model_file(arm,seed)
            if not old.load_state_record(path,signature()):
                raise FileNotFoundError(path)
            net = new_model(arm,seed)
            net.load_state_dict(torch.load(path,weights_only=True))
            group[str(seed)] = net.eval()
        members[arm]=group
    return members


@torch.inference_mode()
def score_many(starts, context):
    # Stage 191 implements the same frozen forward model for a batch sharing a native clock.
    if "physics191" not in sys.modules:
        sys.path.insert(0,str(HERE.parent / "tracker191"))
    from physics191 import forecast as batch_forecast
    truth, fc, q_ref, coords, vols = context
    metrics = []
    for chunk in np.array_split(starts, (len(starts)+15)//16):
        end, _ = batch_forecast(torch.as_tensor(chunk, dtype=torch.float64), fc.layout, fc.plan, fc.clock, fc.hours)
        q = fc.readout(end.numpy())
        diff = (q[:,1] - q[:,0]) - (q_ref[1] - q_ref[0])
        numer = 100 * np.linalg.norm(diff, axis=-1)
        for start,n in zip(chunk,numer,strict=True):
            err = old.projected_iodine(np.log(start / truth),vols,len(coords[1])-1)
            iodine = np.sqrt(np.sum(vols*err**2)/vols.sum())
            axial = abs(old.legacy.signal_axes(start,coords[1],coords[2])[1] -
                        old.legacy.signal_axes(truth,coords[1],coords[2])[1])
            vals = [iodine,axial,n/np.linalg.norm(q_ref[1]-q_ref[0]),n/np.linalg.norm(q_ref[0])]
            if not np.isfinite(vals).all():
                raise ArithmeticError("Invalid propagated metric")
            metrics.append(dict(zip(old.METRICS,map(float,vals),strict=True)))
    return metrics


@torch.inference_mode()
def evaluate_case(a, context, networks):
    views = prepare(a)
    rows = stack(views)
    names = a["conditions"].tolist()
    starts = [context[0]]
    keys = []
    basis, origin = a["B_a"], a["prior_issue"]
    def add(arm, member, coords):
        fields = origin*np.exp(np.einsum("vm,min->vin",coords,basis))
        starts.extend(fields)
        keys.extend((arm,member,name) for name in names)
    for arm in LINEAR:
        add(arm,"ensemble",np.stack([v[arm] for v in views]))
    for arm, members in networks.items():
        coords = []
        for seed,net in members.items():
            delta = predict(net, arm, rows, slice(None))[0].numpy().astype(np.float64)
            coords.append(delta)
            add(arm,seed,delta)
        add(arm,"ensemble",np.mean(coords,axis=0))
    scores = score_many(np.stack(starts),context)
    # An independent scalar forward pass on an actual predicted issue state in each case.
    scalar = old.score_state(starts[1],*context)
    for k in old.METRICS:
        np.testing.assert_allclose(scores[1][k],scalar[k],atol=1e-8,rtol=1e-8)
    models = {}
    for (arm,seed,name),score in zip(keys,scores[1:],strict=True):
        models.setdefault(arm,{}).setdefault(seed,{})[name]=score
    for memb in models.values():
        for m in memb.values():
            draws = [m[k] for k in names if k.startswith("noisy_missing_")]
            assert len(draws) == 3
            m["noisy_missing"] = {k:float(np.mean([d[k] for d in draws])) for k in old.METRICS}
    return dict(group=str(a["group"]),layout=int(a["layout"]),conditions=names,models=models,
                true_issue=scores[0], scalar_batch_parity_max=max(abs(scores[1][k]-scalar[k]) for k in old.METRICS),
                sham_edges_total_and_deranged=rows["sham_edges"].tolist())


def summarize(cases):
    models=next(iter(cases.values()))["models"]
    contrasts=[("diagonal_R","residual_R"),("XeSINE","residual_R"),("XeSINE","XeSINE-white"),
               ("XeSINE","TempXeSINE-Real"),("TempXeSINE-Sham","TempXeSINE-Real"),
               ("LagDiff-Fixed","TempXeSINE-Real"),("XeSINE-white","TempXeSINE-Real")]
    result={}
    for member in ("ensemble",*map(str,SEEDS)):
        def select(case,arm):
            return case["models"][arm]["ensemble" if arm in LINEAR else member]
        conditions=list(select(next(iter(cases.values())),"XeSINE"))
        medians={a:{c:{k:float(np.median([select(x,a)[c][k] for x in cases.values()]))
                          for k in old.METRICS} for c in conditions} for a in models}
        pairs={}
        for base,cand in contrasts:
            pairs[f"{cand}_vs_{base}"]={c:{k:old.paired_contrast(cases,c,
                lambda x:select(x,base),lambda x:select(x,cand),k) for k in old.METRICS} for c in conditions}
        result[member]=dict(trajectory_absolute_medians=medians, paired=pairs)
    return dict(cases=len(cases),groups=len({r["group"] for r in cases.values()}),
                true_issue={k:float(np.median([r["true_issue"][k] for r in cases.values()])) for k in old.METRICS},
                results=result)


def evaluate(cohorts):
    import data196
    ident = signature()
    members = load_members()
    checkpoint_hashes={f"{arm}_{s}":old.hash_file(model_file(arm,s)) for arm in LEARNED for s in SEEDS}
    identity = old.canonical_digest([ident,checkpoint_hashes])
    folder=HERE/"scored"
    folder.mkdir(exist_ok=True)
    for cohort in cohorts:
        roster=old.read_json(CACHE/f"{cohort}.json")["files"]
        cases={}
        for name in roster:
            path=CACHE/name
            dest=folder/(path.stem+".json")
            if dest.exists() and (record:=old.read_json(dest))["identity"]==identity:
                case,value=record["case"],record["metrics"]
            else:
                with np.load(path,allow_pickle=False) as a:
                    if str(a["fingerprint"]) != old.read_json(CACHE/"READY_train.json")["fingerprint"]:
                        raise ValueError("Evaluation cache provenance differs")
                    case=str(a["case"])
                    value=evaluate_case(a,data196.score_context(a),members)
                old.replay194.save_json(dest,dict(identity=identity,case=case,metrics=value))
                print(f"Scored {cohort}/{case}",flush=True)
            cases[case]=value
        old.replay194.save_json(HERE/f"results_{cohort}.json",dict(identity=identity,cases=cases,summary=summarize(cases)))
    return identity


def merge(identity):
    cohorts={s:old.read_json(HERE/f"results_{s}.json") for s in ("dev","184","171")}
    if any(r["identity"] != identity for r in cohorts.values()):
        raise ValueError("Different evaluation runs")
    old.replay194.save_json(HERE/"step12_results.json",dict(identity=identity,seeds=list(SEEDS),epochs=EPOCHS,
        parameters_per_learned_member=N_PARAMS, arms=[*LINEAR,*LEARNED],
        objective="Stage 188 L0 continuation; six legacy views plus three paired Gaussian/dropout realizations; one view per training history/epoch",
        primary="holdout171/noisy_missing/q24_pct; average three paired draws within trajectory before grouping",
        pairing="Baseline minus candidate; mean within operating group, median over groups; 10000 paired percentile bootstrap draws",
        linear="One deterministic fit per covariance; repeated only as a shared comparator for the three seeds",
        ensemble="Mean log-issue increment over three members before frozen Bateman and H4",
        cohorts=cohorts))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-seed",type=int,choices=SEEDS)
    parser.add_argument("--evaluate",nargs="+",choices=("dev","184","171"))
    parser.add_argument("--merge",action="store_true")
    parser.add_argument("--threads",type=int,default=2)
    args=parser.parse_args()
    old.replay194.set_threads(args.threads)
    if args.fit_seed:
        fit_seed(args.fit_seed)
    elif args.evaluate:
        evaluate(args.evaluate)
    elif args.merge:
        merge(old.read_json(HERE/"results_dev.json")["identity"])
    else:
        training = training_table()
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda seed:fit_seed(seed,training),SEEDS))
        del training
        merge(evaluate(("dev","184","171")))
