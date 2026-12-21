"""Command-line interface: curationverse audit your.csv."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from curationverse.conformal import conformal_quantile
from curationverse.curate import deduplicate, standardize, strip_salts
from curationverse.features import ecfp4_matrix
from curationverse.split import scaffold_overlap, scaffold_split
from curationverse.stable import stable_key


def _variants(task: str) -> dict:
    return {
        "raw": lambda df: df,
        "strip": lambda df: strip_salts(df),
        "std": lambda df: standardize(df),
        "std+dedup": lambda df: deduplicate(standardize(df), task=task),
    }


def _run_variant(data, task, n_seeds, alpha, test_size, calib_frac):
    data = data.assign(_stable_key=[stable_key(s) for s in data["smiles"]]).sort_values(["_stable_key", "target", "smiles"], kind="mergesort").drop(columns="_stable_key").reset_index(drop=True)
    train, test = scaffold_split(data, test_size=test_size)
    overlap = scaffold_overlap(train, test)

    X_train = ecfp4_matrix(train["smiles"])
    X_test = ecfp4_matrix(test["smiles"])
    y_train = train["target"].to_numpy()
    y_test = test["target"].to_numpy()
    if task == "classification":
        y_train = y_train.astype(int)
        y_test = y_test.astype(int)

    covs, extras = [], []
    for s in range(n_seeds):
        rng = np.random.RandomState(s)
        perm = rng.permutation(len(train))
        n_calib = max(1, int(round(calib_frac * len(train))))
        calib_idx = perm[:n_calib]
        fit_idx = perm[n_calib:]

        if task == "classification":
            model = RandomForestClassifier(
                n_estimators=200, n_jobs=-1, random_state=s
            )
            model.fit(X_train[fit_idx], y_train[fit_idx])
            p_calib = model.predict_proba(X_train[calib_idx])[:, 1]
            scores = np.where(y_train[calib_idx] == 1, 1.0 - p_calib, p_calib)
            q = conformal_quantile(scores, alpha=alpha)
            p_test = model.predict_proba(X_test)[:, 1]
            in_1 = (1.0 - p_test) <= q
            in_0 = p_test <= q
            covered = np.where(y_test == 1, in_1, in_0)
            set_size = in_1.astype(int) + in_0.astype(int)
            covs.append(float(covered.mean()))
            extras.append(float(set_size.mean()))
        else:
            model = RandomForestRegressor(
                n_estimators=200, n_jobs=-1, random_state=s
            )
            model.fit(X_train[fit_idx], y_train[fit_idx])
            calib_res = np.abs(
                y_train[calib_idx] - model.predict(X_train[calib_idx])
            )
            q = conformal_quantile(calib_res, alpha=alpha)
            preds = model.predict(X_test)
            covered = (y_test >= preds - q) & (y_test <= preds + q)
            covs.append(float(covered.mean()))
            extras.append(float(2.0 * q))

    row = {
        "n_rows": len(data),
        "n_train": len(train),
        "n_test": len(test),
        "n_scaffold_overlap": overlap,
        "coverage_mean": float(np.mean(covs)),
        "coverage_std": float(np.std(covs, ddof=1)) if len(covs) > 1 else 0.0,
    }
    if task == "classification":
        row["avg_set_size_mean"] = float(np.mean(extras))
    else:
        row["interval_width_mean"] = float(np.mean(extras))
    return row


def audit(csv_path, smiles_col, target_col, task, alpha, n_seeds, test_size, calib_frac):
    df = pd.read_csv(csv_path)
    if smiles_col not in df.columns:
        raise SystemExit(
            f"Column '{smiles_col}' not found. Available columns: {list(df.columns)}"
        )
    if target_col not in df.columns:
        raise SystemExit(
            f"Column '{target_col}' not found. Available columns: {list(df.columns)}"
        )

    base = df[[smiles_col, target_col]].rename(
        columns={smiles_col: "smiles", target_col: "target"}
    )
    if task == "classification":
        base["target"] = base["target"].astype(int)

    rows = []
    for name, fn in _variants(task).items():
        data = fn(base)
        res = _run_variant(data, task, n_seeds, alpha, test_size, calib_frac)
        res["variant"] = name
        rows.append(res)
    return pd.DataFrame(rows)


def write_report(results, out_dir, task, alpha, nominal):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = out_dir / "audit_summary.csv"
    results.to_csv(csv_out, index=False)

    html_rows = "\n".join(
        "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>"
        for row in results.round(3).values.tolist()
    )
    header = "".join(f"<th>{c}</th>" for c in results.columns)
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>curationverse audit</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem; }}
table {{ border-collapse: collapse; }}
th, td {{ border: 1px solid #ccc; padding: 6px 12px; text-align: right; }}
th {{ background: #f0f0f0; }}
</style></head><body>
<h1>curationverse audit</h1>
<p>task: <b>{task}</b> &nbsp; alpha: <b>{alpha}</b> &nbsp; nominal: <b>{nominal:.2f}</b></p>
<table><thead><tr>{header}</tr></thead><tbody>{html_rows}</tbody></table>
</body></html>"""
    html_out = out_dir / "report.html"
    html_out.write_text(html)
    return csv_out, html_out


def main():
    parser = argparse.ArgumentParser(
        prog="curationverse",
        description="Audit conformal coverage across molecular curation pipelines.",
    )
    parser.add_argument("command", choices=["audit"], help="subcommand")
    parser.add_argument("csv_path", help="CSV with SMILES and target columns")
    parser.add_argument("--smiles-col", default="smiles")
    parser.add_argument("--target-col", default="target")
    parser.add_argument(
        "--task", choices=["regression", "classification"], default="regression"
    )
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--calib-frac", type=float, default=0.2)
    parser.add_argument("--out-dir", default="audit_report")

    args = parser.parse_args()

    results = audit(
        args.csv_path, args.smiles_col, args.target_col,
        args.task, args.alpha, args.seeds, args.test_size, args.calib_frac,
    )
    nominal = 1.0 - args.alpha
    pd.set_option("display.width", 160)
    print()
    print(f"Nominal coverage: {nominal:.2f}   task: {args.task}   seeds: {args.seeds}")
    print(results.round(3).to_string(index=False))
    print()
    csv_out, html_out = write_report(
        results, args.out_dir, args.task, args.alpha, nominal
    )
    print(f"Summary CSV: {csv_out}")
    print(f"Report HTML: {html_out}")


if __name__ == "__main__":
    main()
