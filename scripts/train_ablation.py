"""Experiment 3. Refit at fixed Experiment 2 epoch budgets, including matched controls."""
import argparse
import json
import pandas as pd
import torch
from ajile_dataset import ROOT, LAGS, AJILEDataset
from motor_models import IND, FREQS, tokens
from train_detection import train, evaluate, record, SEEDS
from run_baselines import metrics

OUT = ROOT/"outputs/experiment3"
PREV = ROOT/"outputs/experiment2"
LOW = (4,6)
ADDS = {"add4":(4,), "add6":(6,), "add46":LOW}
CONDITIONS = {"full":FREQS, **{f"drop{f}":tuple(h for h in FREQS if h!=f) for f in FREQS},
              "matched":FREQS, **{k:FREQS+v for k,v in ADDS.items()},
              **{"edge_"+k:FREQS+v for k,v in ADDS.items()}}


def transform(x):
    high = tokens(x).reshape(len(x),10,64,7)
    low = tokens(x, LOW).reshape(len(x),10,64,2)
    corrected = tokens(x, LOW, edge_correct=True).reshape_as(low)
    return torch.cat((high,low,corrected),-1)


def masked(bank, name):
    if name=="full" or name.startswith("drop"):
        out = bank[...,:7].clone()
        slots = FREQS
    else:
        extra = bank[...,9:] if name.startswith("edge_") else bank[...,7:9]
        out = torch.cat((bank[...,:7],extra),-1)
        slots = FREQS+LOW
    for j,hz in enumerate(slots):
        if hz not in CONDITIONS[name]:
            out[...,j] = 0
    return out.flatten(2)


def prepare(split,lag):
    ds = AJILEDataset(split, lag_ms=lag)
    x = torch.stack([r["x"] for r in ds])
    bank = torch.cat([transform(b) for b in x.split(8)])
    assert torch.isfinite(bank).all()
    meta = ds.rows[["session","pair_id","anchor_s","hour","label","stop_sample","fold"]]
    meta = meta.rename(columns={"label":"y"}).assign(split=split,start_sample=meta.stop_sample-1000)
    return bank,(torch.arange(len(x)),meta)


def run(lag):
    out = OUT/f"{lag}ms"
    out.mkdir(exist_ok=True,parents=True)
    source = PREV/f"{lag}ms/config.json"
    cfg = json.loads(source.read_text())
    assert cfg["lag_ms"]==lag and cfg["seeds"]==list(SEEDS) and cfg["task"]=="anticipation"
    epochs = cfg["epochs"]["IND"]
    config = dict(lag_ms=lag,epochs=epochs,seeds=SEEDS,conditions=CONDITIONS,slots=FREQS+LOW,
                  lr=.003,batch=32,protocol="p90_span",source=str(source.relative_to(ROOT)))
    (out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    bank,group = prepare("train",lag)
    print(lag,"training",epochs,flush=True)
    models = {}
    for name in CONDITIONS:
        features = masked(bank,name)
        n = features.shape[-1]//64
        for seed in SEEDS:
            model,_,_ = train("IND",seed,(features,),group,epochs,factory=lambda: IND(n))
            torch.save(model.state_dict(),out/f"{name}_{seed}.pt")
            models[name,seed] = model
    rows,stats = [],[]
    for split in ("cross_day","cross_subject"):
        bank,(idx,meta) = prepare(split,lag)
        for name in CONDITIONS:
            features = masked(bank,name)
            for seed in SEEDS:
                score = evaluate(models[name,seed],(features,),idx)
                pred = record(meta,"IND",seed,score).assign(condition=name,lag_ms=lag)
                rows.append(pred)
                stats.append(dict(lag_ms=lag,split=split,condition=name,seed=seed,**metrics(pred)))
    pd.concat(rows,ignore_index=True).to_csv(out/"predictions.csv",index=False)
    pd.DataFrame(stats).to_csv(out/"metrics.csv",index=False)
    print(lag,"finished",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lags",nargs="+",type=int,choices=LAGS,default=LAGS)
    torch.set_num_threads(2)
    torch.backends.nnpack.set_flags(False)
    for lag in parser.parse_args().lags:
        run(lag)
