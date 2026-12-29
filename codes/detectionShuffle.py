"""Deep label-swap diagnostic for movement detection (single and pooled runs).
Reuse the two saved manifests; per-fold masks are shared by both architectures.
"""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def flip_labels(frame, swaps):
    offsets = frame.session.map({'sub-01_ses-3':0, 'sub-01_ses-5':24})
    assert not offsets.isna().any()
    return frame.y.to_numpy() ^ swaps[(frame.hour + offsets).to_numpy()]


def main(mode):
    if mode == 'double':
        base = ROOT/'outputs/multiday'
        sys.path.insert(0, str(base/'scripts'))
        if (base/'scripts/train_detection.py').exists():
            from train_detection import prepare, train, evaluate
        else:
            from detectionTrain import prepare, train, evaluate
    else:
        base = ROOT
        from detectionTrain import prepare, train, evaluate
    epochs = json.loads((base/'outputs/experiment1/deep/config.json').read_text())['epochs']
    data, folds = prepare([(s,f) for f in range(1,6) for s in ('train','validation')])
    out = ROOT/'outputs/supplement'
    out.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(17)
    records = []
    for iteration in range(10):
        swaps = rng.integers(2,size=24 if mode=='single' else 72)
        for model in ('IND','EEGNet'):
            results = []
            for f in range(1,6):
                ix, tr = folds['train',f]
                vx, va = folds['validation',f]
                assert set(tr.pair_id).isdisjoint(va.pair_id)
                labels = tr.assign(y=flip_labels(tr,swaps))
                net,_,_ = train(model,17,data[model],(ix,labels),epochs[model])
                auc = roc_auc_score(flip_labels(va,swaps),evaluate(net,data[model],vx))
                results.append(auc)
            records.append(dict(iteration=iteration,model=model,mean_fold_auc=np.mean(results)))
        print(mode,iteration+1,flush=True)
        pd.DataFrame(records).to_csv(out/f'detection_shuffle_{mode}.csv',index=False)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('single','double'))
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    main(parser.parse_args().mode)
