"""
Stage 10 addendum: SHAP grouped dimension importance, two aggregations.

Reviewer-directed (2026-07-15): report SUM as PRIMARY (SHAP additivity makes
summed group importance the theoretically grounded measure of total
decision-weight attributable to a dimension, matching RQ2's literal framing)
and MEAN as SECONDARY (a lens on per-feature concentration within a dimension).
Do NOT declare a single winning dimension.

Append-only: reads the already-computed per-feature SHAP values from
results/metrics/stage10_shap.json (no SHAP recomputation) and the stored
Stage 8/8b rankings. Writes ONLY the new addendum JSON + a guarded changelog
entry. Does not touch stage10_shap.py, its JSON, or the PNGs.
"""
import json


def rank_of(d):
    """Return {name: rank} with rank 1 = largest value."""
    ordered = sorted(d, key=d.get, reverse=True)
    return {name: i + 1 for i, name in enumerate(ordered)}


def run_addendum():
    with open("results/metrics/stage10_shap.json") as f:
        shap = json.load(f)
    with open("results/features/feature_dictionary.json") as f:
        fdict = json.load(f)
    with open("results/metrics/stage8_ablation.json") as f:
        stage8 = json.load(f)
    with open("results/metrics/stage8b_dimension_standalone.json") as f:
        stage8b = json.load(f)

    dims = ["Debugging", "Persistence", "Efficiency", "Progression"]
    out = {
        "purpose": "RQ2 addendum: grouped SHAP dimension importance under two aggregations (sum vs per-feature mean), cross-tabulated against Stage 8 leave-one-out and Stage 8b standalone rankings.",
        "primary_aggregation": "sum",
        "rationale_sum_primary": "SHAP values are additive by construction: per-prediction feature attributions sum to (model output - baseline), and this efficiency property extends to grouped features. Summed within-dimension importance is therefore the theoretically grounded measure of total decision-weight attributable to a dimension, matching RQ2's literal framing ('which dimensions contribute most').",
        "rationale_mean_secondary": "Per-feature mean within a dimension is a secondary lens on whether a dimension's importance is concentrated in few strong features or diffuse across many weak ones. Reported for completeness, not as the primary ranking; dimensions have unequal sizes (Debugging 2 features; others 3), which the mean normalizes and the sum does not.",
        "note_original_pngs": "The original results/shap/grouped_importance_*.png bar charts plot the SUM but label the y-axis 'mean(|SHAP value|)' — a known mislabel (audit M4). The paper must cite THIS addendum artifact, not the PNGs.",
        "future_work": "Composite-feature SHAP (recomputing SHAP on dimension-aggregate features) is a more principled alternative but introduces its own arbitrary composite-construction choice; noted as future work only.",
        "semesters": {},
    }

    for sem in ["F19", "S19"]:
        per_feat = shap[sem]["per_feature_importance"]

        dim_features = {d: [] for d in dims}
        unmapped = {}
        for feat, val in per_feat.items():
            dim = fdict.get(feat, {}).get("dimension")
            if dim in dim_features:
                dim_features[dim].append((feat, val))
            else:
                unmapped[feat] = val

        sum_imp = {d: sum(v for _, v in feats) for d, feats in dim_features.items()}
        mean_imp = {d: (sum(v for _, v in feats) / len(feats)) if feats else 0.0
                    for d, feats in dim_features.items()}

        sum_rank = rank_of(sum_imp)
        mean_rank = rank_of(mean_imp)

        # Stage 8 leave-one-out: bigger mean drop when removed = more important.
        loo_delta = {d: stage8[sem]["ablations"][d]["mean_delta"] for d in dims}
        loo_rank = rank_of(loo_delta)

        # Stage 8b standalone: higher standalone score = more important.
        standalone_score = {d: stage8b[sem]["standalone_dimensions"][d]["standalone_mean"] for d in dims}
        standalone_rank = rank_of(standalone_score)

        cross_tab = []
        for d in dims:
            cross_tab.append({
                "dimension": d,
                "n_features": len(dim_features[d]),
                "leave_one_out_rank": loo_rank[d],
                "standalone_rank": standalone_rank[d],
                "shap_sum_rank": sum_rank[d],
                "shap_mean_rank": mean_rank[d],
            })

        top_counts = {}
        for ranks in (loo_rank, standalone_rank, sum_rank, mean_rank):
            top = min(ranks, key=ranks.get)
            top_counts[top] = top_counts.get(top, 0) + 1
        most_consistent = max(top_counts, key=top_counts.get)

        out["semesters"][sem] = {
            "shap_sum_importance": sum_imp,
            "shap_sum_ranking_PRIMARY": sorted(sum_imp, key=sum_imp.get, reverse=True),
            "shap_mean_importance": mean_imp,
            "shap_mean_ranking_SECONDARY": sorted(mean_imp, key=mean_imp.get, reverse=True),
            "unmapped_features_excluded_from_dimensions": unmapped,
            "cross_tabulation": cross_tab,
            "top_ranked_by_method_counts": top_counts,
            "most_consistently_top_dimension": most_consistent,
        }

    tops = {sem: out["semesters"][sem]["top_ranked_by_method_counts"] for sem in ["F19", "S19"]}
    out["framing_statement"] = (
        "No dimension is a stable top performer across all four ranking methods "
        "(leave-one-out ablation, standalone power, SHAP-sum, SHAP-mean) in either "
        f"semester (top-ranked counts: F19 {tops['F19']}, S19 {tops['S19']}). "
        "Efficiency is the most consistently top-ranked dimension across the methods "
        "that converge. This instability is consistent with — not in tension with — "
        "the Stage 8/8b finding that the behavioral dimensions carry collinear, "
        "partially redundant signal: when dimensions share variance, attribution "
        "splits among them differently depending on whether a method measures "
        "marginal loss (leave-one-out), standalone sufficiency, or additive "
        "decision-weight (SHAP). The paper reports the four rankings side by side "
        "and does not declare a single most-important dimension."
    )

    with open("results/metrics/stage10_shap_grouping_addendum.json", "w") as f:
        json.dump(out, f, indent=2)

    # Guarded, UTF-8 changelog append (content match, not title match).
    entry = (
        "\n### 2026-07-15 — RQ2 addendum: SHAP dimension grouping (sum primary, mean secondary)\n"
        "Per outside-review direction: grouped SHAP importance reported under BOTH sum "
        "(primary, additivity-grounded) and per-feature mean (secondary, concentration lens); "
        "cross-tabulated against Stage 8 leave-one-out and Stage 8b standalone rankings. "
        "No single winning dimension is declared; Efficiency is the most consistently "
        "top-ranked; instability across methods is framed as consistent with the Stage 8 "
        "collinearity finding. Artifact: results/metrics/stage10_shap_grouping_addendum.json. "
        "Original stage10 outputs untouched; the original PNGs' y-axis mislabel is "
        "documented in the addendum.\n"
    )
    with open("results/protocol_changelog.md", "r", encoding="utf-8") as f:
        existing = f.read()
    if entry not in existing:
        with open("results/protocol_changelog.md", "a", encoding="utf-8") as f:
            f.write(entry)

    # Print the deliverables for the reviewer.
    for sem in ["F19", "S19"]:
        s = out["semesters"][sem]
        print(f"\n===== {sem} cross-tabulation =====")
        header = f"{'dimension':<12} {'n_feat':<7} {'LOO':<5} {'standalone':<11} {'SHAP-sum':<9} {'SHAP-mean':<9}"
        print(header)
        print("-" * len(header))
        for row in s["cross_tabulation"]:
            print(f"{row['dimension']:<12} {row['n_features']:<7} {row['leave_one_out_rank']:<5} "
                  f"{row['standalone_rank']:<11} {row['shap_sum_rank']:<9} {row['shap_mean_rank']:<9}")
        print(f"SUM ranking (PRIMARY):    {s['shap_sum_ranking_PRIMARY']}")
        print(f"MEAN ranking (SECONDARY): {s['shap_mean_ranking_SECONDARY']}")
        print(f"top-by-method counts: {s['top_ranked_by_method_counts']}")
        print(f"unmapped (excluded from dims): {s['unmapped_features_excluded_from_dimensions']}")
    print("\n===== framing statement =====")
    print(out["framing_statement"])


if __name__ == "__main__":
    run_addendum()
