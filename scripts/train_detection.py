"""Experiment 1. Select one epoch per architecture from mean validation AUROC."""
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from ajile_dataset import ROOT, AJILEDataset
from motor_models import EEGNet, FastEEGNet, IND, moments, tokens
from run_baselines import metrics

OUT = ROOT/"outputs/experiment1/deep"
SEEDS = (17,29,43)
MODELS = {"EEGNet":FastEEGNet, "IND":IND}
EPOCHS = 30
BATCH = 32


def check_fast():
    torch.manual_seed(17)
    ref, fast = EEGNet(), FastEEGNet()
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(4,64,1000)*30+5
    for training in (True,False):
        for m in (ref,fast):
            m.train(training)
            m.zero_grad()
        torch.manual_seed(29)
        a = ref(x)
        torch.manual_seed(29)
        b = fast(x)
        torch.testing.assert_close(a,b,atol=2e-5,rtol=1e-4)
        a.sum().backward()
        b.sum().backward()
        for p,q in zip(ref.parameters(),fast.parameters()):
            torch.testing.assert_close(p.grad,q.grad,atol=1e-4,rtol=1e-3)
    print("EEGNet forward and gradient checks passed",flush=True)


def prepare(splits, lag_ms=None):
    # Compute each deterministic window transform only once, without fitting any statistic.
    lookup, raw, groups = {}, [], {}
    for split,fold in splits:
        ds = AJILEDataset(split,fold=fold,task="detection" if lag_ms is None else "anticipation",lag_ms=lag_ms)
        idx = []
        for i,row in ds.rows.iterrows():
            key = (row.session,row.stop_sample)
            if key not in lookup:
                lookup[key] = len(raw)
                raw.append(ds[i]["x"])
            idx.append(lookup[key])
        meta = ds.rows[["session","pair_id","anchor_s","hour","label","detection_start",
                        "stop_sample","fold"]].rename(columns={"label":"y","detection_start":"start_sample"})
        meta["start_sample"] = meta.stop_sample - 1000
        groups[split,fold] = (torch.tensor(idx),meta.assign(split=split))
    x = torch.stack(raw)
    mu, gram = zip(*(moments(b) for b in x.split(8)))
    wave = torch.cat([tokens(b) for b in x.split(8)])
    assert torch.isfinite(wave).all() and wave.shape == (len(raw),10,448)
    return {"EEGNet":(x,torch.cat(mu),torch.cat(gram)), "IND":(wave,)}, groups


def evaluate(net, data, idx):
    net.eval()
    with torch.no_grad():
        logits = torch.cat([net(data[0][i]) for i in idx.split(BATCH)])
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite logits")
        return (logits[:,1]-logits[:,0]).numpy()


def train(name,seed,data,group,epochs,valid=None, *, factory=None):
    torch.manual_seed(seed)
    model = (factory or MODELS[name])()
    opt = torch.optim.Adam(model.parameters(),lr=.003)
    idx, meta = group
    y = torch.tensor(meta.y.values,dtype=torch.long)
    rng = torch.Generator().manual_seed(seed)
    history, scores = [], []
    for epoch in range(1,epochs+1):
        model.train()
        loss_sum = 0.
        for j in torch.randperm(len(idx),generator=rng).split(BATCH):
            opt.zero_grad(set_to_none=True)
            logits = model(*(v[idx[j]] for v in data))
            loss = torch.nn.functional.cross_entropy(logits,y[j])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            opt.step()
            if name=="EEGNet":
                model.constrain()
            loss_sum += loss.item()*len(j)
        if valid is not None:
            score = evaluate(model,data,valid[0])
            scores.append(score)
            history.append(dict(model=name,seed=seed,fold=int(meta.fold.iloc[0]),epoch=epoch,
                                loss=loss_sum/len(idx),auc=roc_auc_score(valid[1].y,score)))
    return model,history,scores


def record(meta,name,seed,score):
    return meta.assign(model=name,seed=seed,score=score,
                       probability=torch.sigmoid(torch.tensor(score,dtype=torch.float64)).numpy(),
                       prediction=(score>=0).astype(int))


def main(lag_ms=None, out=OUT):
    out.mkdir(parents=True,exist_ok=True)
    check_fast()
    folds = range(1,6)
    data,groups = prepare([("train",0)]+[(s,f) for f in folds for s in ("train","validation")], lag_ms)
    logs, cached, selected, predictions = [],{}, {}, []
    for name in MODELS:
        for f in folds:
            tr,va = groups["train",f],groups["validation",f]
            assert set(tr[1].pair_id).isdisjoint(va[1].pair_id)
            for seed in SEEDS:
                _,h,cached[name,f,seed] = train(name,seed,data[name],tr,EPOCHS,va)
                logs.extend(h)
            print(name,f,"complete",flush=True)
        hist = pd.DataFrame(logs)
        hist.to_csv(out/"learning_curves.csv",index=False)
        epoch = int(hist[hist.model==name].groupby("epoch").auc.mean().idxmax())
        selected[name] = epoch
        for f in folds:
            for seed in SEEDS:
                predictions.append(record(groups["validation",f][1],name,seed,cached[name,f,seed][epoch-1]))
        print(name,epoch,flush=True)
    config = dict(epochs=selected, seeds=SEEDS, lr=.003, max_epochs=EPOCHS, batch_size=BATCH,
                  task="detection" if lag_ms is None else "anticipation",lag_ms=lag_ms,protocol="p90_span",threshold=.5, torch_version=str(torch.__version__))
    (out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    trained = {}
    for name in MODELS:
        for seed in SEEDS:
            net,_,_ = train(name,seed,data[name],groups["train",0],selected[name])
            torch.save(net.state_dict(),out/f"{name}_{seed}.pt")
            trained[name,seed] = net
    test,sets = prepare([("cross_day",0),("cross_subject",0)], lag_ms)
    for (name,seed),model in trained.items():
        for idx,meta in sets.values():
            predictions.append(record(meta,name,seed,evaluate(model,test[name],idx)))
    pred = pd.concat(predictions,ignore_index=True)
    pred.to_csv(out/"predictions.csv",index=False)
    report = []
    for (name,seed,split,f),g in pred.groupby(["model","seed","split","fold"]):
        report.append(dict(model=name,seed=seed,split=split,fold=f,**metrics(g)))
    df = pd.DataFrame(report)
    df.to_csv(out/"seed_metrics.csv",index=False)
    print(df.groupby(["model","split"])[["auc","balanced_accuracy"]].mean())


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.nnpack.set_flags(False)
    main()
