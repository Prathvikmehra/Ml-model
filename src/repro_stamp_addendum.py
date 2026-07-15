import json
import hashlib
import sys

def get_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()

def add_stamps():
    files_to_hash = [
        "data/processed/f19_features_imputed.csv",
        "data/processed/s19_features_imputed.csv",
        "data/processed/f19_labels.csv",
        "data/processed/s19_labels.csv"
    ]
    
    hashes = {f: get_hash(f) for f in files_to_hash}
    
    stamp = {
        "seed": 42,
        "input_files_sha256": hashes,
        "note": "added retrospectively 2026-07-15 per audit M3; original runs 2026-07-13/14"
    }

    # We will get library versions dynamically to be safe:
    import numpy
    import pandas
    import sklearn
    import xgboost
    import lightgbm
    stamp["library_versions"] = {
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "lightgbm": lightgbm.__version__
    }

    target_jsons = [
        "results/metrics/stage8_ablation.json",
        "results/metrics/stage8b_dimension_standalone.json",
        "results/metrics/model_freeze_sanity.json",
        "results/metrics/outcome_baseline.json"
    ]
    
    for tj in target_jsons:
        with open(tj, "r") as f:
            data = json.load(f)
            
        data["repro_addendum_2026-07-15"] = stamp
        
        if "outcome_baseline" in tj:
            data["rq1_prespecified_prediction"] = {
                "text": "outcome-only baseline ≈ chance for F19, slightly above for S19 (derived from Stage 2 probe correlations r≈0.03 F19 / r≈0.27 S19)",
                "provenance": "specified in written commissioning instructions before execution; added to this artifact retrospectively 2026-07-15 per audit M3 \u2014 see changelog 2026-07-14 provenance entry"
            }
            
        with open(tj, "w") as f:
            json.dump(data, f, indent=2)

if __name__ == "__main__":
    add_stamps()
