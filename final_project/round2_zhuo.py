"""Replicate the authors' released split and transfer their fixed model to Matbench."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from audit_band_gaps import official_rows
from train_screening import GAP_HASH, SPLITS_PATH, SPLITS_HASH, ranks

PROJECT = Path(__file__).resolve().parent


def model(classify):
    estimator = SVC(C=10**1.5, gamma=.01) if classify else SVR(C=10, gamma=.01, epsilon=.1)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)


def main(out):
    data = PROJECT / "work/zhuo"
    for name, digest in [("elements.xlsx","ab6466d0654b1fe23535548b8978e1eea69e7e27c37919fd8e7a1b09df7d0211"),
                         ("Training_Set.xlsx","5472303da329a461eaff86e5f85cd873c2f03504bf20b5344e916d536ac36f9f")]:
        assert hashlib.sha256((data/name).read_bytes()).hexdigest() == digest
    out.mkdir(exist_ok=False)
    summary = {"author_split":{}, "folds":[]}
    for sheet, start in [(0,3),(1,2)]:
        frame = pd.read_excel(data/"Training_Set.xlsx",sheet_name=sheet)
        X = frame.iloc[:,start:start+136].to_numpy(float)
        y = frame.iloc[:,start-1].to_numpy(int if sheet==0 else float)
        tr, te = train_test_split(np.arange(len(y)),test_size=.1,random_state=15)
        pred = model(sheet==0).fit(X[tr],y[tr]).predict(X[te])
        metrics = {"accuracy":accuracy_score(y[te],pred)} if sheet==0 else {
            "rmse":root_mean_squared_error(y[te],pred),"r2":r2_score(y[te],pred)}
        summary["author_split"][str(sheet)] = dict(train=len(tr), test=len(te), **metrics)
        pd.DataFrame({"source_row":te,"target":y[te],"prediction":pred}).to_csv(out/f"author-sheet-{sheet}.csv",index=False)
    elements = pd.read_excel(data/"elements.xlsx").set_index("Symbol")
    rows = official_rows(PROJECT/"work/data/matbench_expt_gap.json.gz",GAP_HASH)
    X = []
    for formula,_ in rows:
        fraction = Composition(formula).fractional_composition.as_dict()
        table = elements.loc[list(fraction)].to_numpy()
        X.append(np.r_[np.array(list(fraction.values())) @ table,np.nanmax(table,axis=0)-np.nanmin(table,axis=0),np.nanmax(table,axis=0),np.nanmin(table,axis=0)])
    X = np.array(X)
    summary["incomplete_feature_formulas"] = [rows[i][0] for i in np.flatnonzero(np.isnan(X).any(axis=1))]
    assert not np.isinf(X).any()
    y = np.array([v for _,v in rows])
    ids = np.array([f"mb-expt-gap-{i:04d}" for i in range(1,len(rows)+1)])
    split = SPLITS_PATH.read_bytes()
    assert hashlib.sha256(split).hexdigest()==SPLITS_HASH
    with gzip.open(out/"oof.csv.gz","wt") as f:
        wr=csv.writer(f);wr.writerow(["fold","id","target","pred_positive","pred_gap","rank"])
        for fold,s in json.loads(split)["splits"]["matbench_expt_gap"].items():
            tr,te=([int(i.split("-")[-1])-1 for i in s[k]] for k in ("train","test"))
            tr_pos=[i for i in tr if y[i]>0]
            positive=model(True).fit(X[tr],y[tr]>0).predict(X[te])
            raw=model(False).fit(X[tr_pos],y[tr_pos]).predict(X[te])
            pred=np.round(np.where(positive,raw,0.),2)
            rank=ranks(pred,ids[te]);actual=y[te]
            wr.writerows(zip([fold]*len(te),ids[te],actual,positive,pred,rank))
            summary["folds"].append(dict(fold=fold,accuracy=accuracy_score(actual>0,positive),
                mae=mean_absolute_error(actual,pred),rmse=root_mean_squared_error(actual,pred),
                positive_mae=mean_absolute_error(actual[actual>0],pred[actual>0]),
                hits=int(np.sum((actual>3)&(rank<=math.ceil(len(te)*.10))))))
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT/"runs/zhuo-round2")
    main(parser.parse_args().output)
