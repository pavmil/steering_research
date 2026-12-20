"""Read-only paired reanalysis of completed experiments 24 and 25. No model or test access."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from . import simulator as S
from .nonlinear import Predictor, _soft_gate, _distances
from .store import Store, file_sha

RUNS = {
    25: ("20261218-022315_objective-55_504b63", "20261218-033859_objective-110_94f760",
         "20261218-045525_objective-220_e9f664"),
    24: ("20261217-031222_nonlinear-55_f6a787", "20261217-052118_nonlinear-110_10bcc8",
         "20261217-070853_nonlinear-220_c7005e")}
EXPERTS = ("original", "pair", "search", "krr1_a1", "last")
METHODS = {27: ("original", "pair", "lora"), 28: ("original", "pair", "lora"),
           29: (*EXPERTS, "lora"), 30: ("moe2", "moe4"), 31: ("knn5", "knn15"), 32: ("krr1", "krr2")}


def _ratio(num, den):
    return num/den if den else np.nan


def _interval(values, mask=None):
    """Resample whole tasks including both branches, even with conditional denominators."""
    a = np.asarray(values, float).reshape(-1, 2)
    b = np.ones_like(a) if mask is None else np.asarray(mask, float).reshape(a.shape)
    idx = np.random.default_rng(2027).integers(len(a), size=(10000, len(a)))
    den = b.sum(1)[idx].sum(1)
    num = (a*b).sum(1)[idx].sum(1)
    return np.quantile(num[den > 0]/den[den > 0], [.025, .975]) if den.any() else (np.nan, np.nan)


def _records(folder, group, names, tasks):
    rows = {}
    meta = {}
    keys = sorted((t.task_id, b) for t in tasks for b in (0, 1))
    by_id = {t.task_id: t for t in tasks}
    for name in names:
        tag = name if name in ("baseline", "lora") else "linmap@"+name
        path = folder / "decisions" / f"transfer-{group}__{tag}.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        records.sort(key=lambda r: (r["task_id"], r["branch"]))
        if [(r["task_id"], r["branch"]) for r in records] != keys:
            raise ValueError(f"{path}: missing/duplicate branches or wrong transfer set")
        for r in records:
            t = by_id[r["task_id"]]
            allowed = t.branch(r["branch"]).allowed_actions
            if (set(r["allowed"]) != allowed or r["ok"] != (r["action"] in allowed)
                    or r["pair_type"] != t.pair_type or r["split"] != "transfer:"+group):
                raise ValueError(f"{path}: mismatch with simulator")
        rows[name] = records
        meta[path.name] = file_sha(path)
    return rows, meta


def _stats(records):
    ok = np.array([r["ok"] for r in records], bool)
    same = np.array([a["action"] == b["action"] for a, b in zip(records[::2], records[1::2])])
    change = np.array([r["pair_type"] == "changing" for r in records[::2]])
    joint = ok.reshape(-1, 2).all(1)
    return dict(success=ok.mean(), sensitivity=(joint & ~same)[change].mean(),
                specificity=(joint & same)[~change].mean())


def _nonlinear(folder, number, n):
    # #24 uses one shared PCA space for all predictors. Do not mix folds or paired branches.
    params = json.loads((folder/"variants.json").read_text())["full"]
    def load(key):
        aid, = params[key]["ids"]
        model = Predictor.load(folder/"nonlinear"/f"full_{aid}.npz")
        if model.fingerprint() != aid:
            raise ValueError("archive fingerprint mismatch")
        return model
    bank = load("knn5")
    x, y = (bank.heads["knn5"][k] for k in ("x", "y"))
    if len(x) != 2*n:
        raise ValueError("unexpected bank size")
    for key in METHODS[number]:
        head = load(key)
        for k, arr in bank.space.items():
            np.testing.assert_allclose(head.space[k], arr)
        h = head.heads[key]
        if number == 30:
            weights = _soft_gate(_distances(x, h["centers"]), h["temp"])
            pred = np.einsum("ni,kij->nkj",np.c_[x,np.ones(len(x))],h["w"])
            mix = np.einsum("nk,nkj->nj", weights, pred)
            yield dict(method=key, mean_top_weight=weights.max(1).mean(),
                       effective_experts=np.exp(-(weights*np.log(weights.clip(min=1e-30))).sum(1)).mean(),
                       min_mean_load=weights.mean(0).min(), max_mean_load=weights.mean(0).max(),
                       rms_change_vs_uniform=np.sqrt(np.mean((mix-pred.mean(1))**2)))
        else:
            np.testing.assert_allclose(h["x"], x)
            dist = cdist(x, x, "sqeuclidean")
            other = np.arange(len(x))[:, None]//2 != np.arange(len(x))[None, :]//2
            if number == 31:
                k = int(h["k"])
                nearest = np.argsort(np.where(other, dist, np.inf), axis=1)[:, :k]
                err = cdist(y, y, "sqeuclidean")
                local = np.take_along_axis(err, nearest, axis=1).mean(1)
                random = (err*other).sum(1)/other.sum(1)
                low, high = _interval(local-random)
                yield dict(method=key, nearest_sq=local.mean(), random_sq=random.mean(),
                           relative_reduction=1-_ratio(local.mean(), random.mean()),
                           delta_low=low, delta_high=high)
            else:
                gram = np.exp(-float(h["gamma"])*dist)
                eig = np.linalg.eigvalsh(gram)
                yield dict(method=key, gamma=float(h["gamma"]), mean_similarity=gram[other].mean(),
                           effective_rank=eig.sum()**2/(eig@eig))


def audit(number, *, source=None, out=None):
    """No fit/selection on transfer. All methods fixed by name, never picked by transfer score."""
    origin = 25 if number <= 29 else 24
    source = Path(source) if source else Store().results
    out = Path(out) if out else source/"ijcai"/str(number)
    out.mkdir(parents=True, exist_ok=True)
    sets = S.build_transfer_set(200, origin*101)
    summary, details, provenance = [], [], []
    for n, run in zip((55,110,220), RUNS[origin]):
        folder = source/"runs"/run
        manifest = json.loads((folder/"manifest.json").read_text())
        if "transfer" not in manifest["stages"] or manifest["run_id"] != run:
            raise ValueError("incomplete or wrong run")
        if number >= 30:
            details.extend(dict(train=n, **r) for r in _nonlinear(folder, number, n))
        for group, tasks in sets.items():
            block = dict(train=n, group=group)
            names = ["baseline", *METHODS[number]]
            if number >= 30:
                names = ["baseline","original","ridge_a1",*(k+"_a1" for k in METHODS[number])]
            rows, hashes = _records(folder,group,names,tasks)
            provenance.append(dict(**block, run_id=run, commit=manifest["git"]["commit"],
                                   flags=manifest["flags"], decisions=hashes))
            ok = {k:np.array([r["ok"] for r in v],bool) for k,v in rows.items()}
            base = ok["baseline"]
            if number == 27:
                for m in METHODS[27]:
                    fix = ok[m] & ~base
                    harm = ~ok[m] & base
                    lo, hi = _interval(ok[m].astype(int)-ok["lora"],base)
                    summary.append(dict(**block,method=m,**_stats(rows[m]),base_wrong=int((~base).sum()),
                                        fixed=int(fix.sum()),fix_rate=_ratio(fix.sum(),(~base).sum()),
                                        base_right=int(base.sum()),broken=int(harm.sum()),
                                        harm_rate=_ratio(harm.sum(),base.sum()),
                                        preservation_vs_lora=(ok[m].astype(int)-ok["lora"])[base].mean(),
                                        low=lo,high=hi))
                    for condition, mask in (("changing","changing"),("invariant","invariant")):
                        idx = np.array([r["pair_type"]==mask for r in rows[m]])
                        details.append(dict(**block,method=m,condition=condition,
                            fix_rate=_ratio(fix[idx].sum(),(~base[idx]).sum()),
                            harm_rate=_ratio(harm[idx].sum(),base[idx].sum())))
            elif number == 28:
                kinds = {t.task_id:S.requirement_kind(t) for t in tasks}
                kind = np.array([kinds[r["task_id"]] for r in rows["baseline"]])
                for m in ("original","pair"):
                    for k in sorted(set(kind)):
                        sel = kind == k
                        lost = sel & ok["lora"] & ~ok[m]
                        won = sel & ~ok["lora"] & ok[m]
                        gap = ok["lora"].astype(int)-ok[m]
                        lo, hi = _interval(gap,sel)
                        summary.append(dict(**block,method=m,requirement=k,n=int(sel.sum()),
                            lora_only=int(lost.sum()),map_only=int(won.sum()),both_wrong=int((sel & ~ok["lora"] & ~ok[m]).sum()),
                            gap=gap[sel].mean(), low=lo,high=hi))
                        for i in np.flatnonzero(lost | won):
                            r=rows[m][i]
                            details.append(dict(**block,method=m,requirement=k,task_id=r["task_id"],branch=r["branch"],
                                pair_type=r["pair_type"],explicit=r["explicit"],position=r["position"],
                                allowed="|".join(r["allowed"]),map_action=r["action"],lora_action=rows["lora"][i]["action"],
                                winner="lora" if lost[i] else "map"))
            elif number == 29:
                matrix = np.stack([ok[m] for m in EXPERTS])
                direct = matrix.any(0).mean()
                pairwise = matrix.reshape(len(matrix),-1,2).mean(2).max(0).mean()
                for j,m in enumerate(EXPERTS):
                    summary.append(dict(**block,method=m,**_stats(rows[m]),
                        unique_correct=int((matrix[j] & (matrix.sum(0)==1)).sum()),
                        oracle_branch=direct,oracle_pair=pairwise,lora=ok["lora"].mean(),
                        all_miss=int((~matrix.any(0)).sum())))
                for a,b in combinations(EXPERTS,2):
                    x,y=ok[a]&~base,ok[b]&~base
                    details.append(dict(**block,a=a,b=b,shared=int((x&y).sum()),a_only=int((x&~y).sum()),
                                       b_only=int((y&~x).sum()),jaccard=_ratio((x&y).sum(),(x|y).sum())))
            else:
                for m in names[1:]:
                    diff = ok[m].astype(int)-ok["ridge_a1"]
                    lo,hi=_interval(diff)
                    summary.append(dict(**block,method=m,**_stats(rows[m]),delta_vs_ridge=diff.mean(),low=lo,high=hi,
                        fixed=int((ok[m]&~base).sum()),broken=int((~ok[m]&base).sum())))
    (out/"sources.json").write_text(json.dumps(provenance,ensure_ascii=False,indent=2))
    frames = pd.DataFrame(summary),pd.DataFrame(details)
    for f, name in zip(frames, ("summary","details")):
        f.to_csv(out/(name+".csv"),index=False)
    return frames
