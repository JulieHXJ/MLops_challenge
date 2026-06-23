import dagster as dg
import pandas as pd


TARGETS = ["f004", "f009", "f021", "f031", "f038", "f044", "f056", "f068", "f081", "f085"]


@dg.asset(
    name="target_diagnostics",
    group_name="data_diagnostics",
    ins={
        "added_graph_features": dg.AssetIn("added_graph_features"),
    },
    io_manager_key="lakefs_io_manager",
)
def target_diagnostics(
    context: dg.AssetExecutionContext,
    added_graph_features: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for target in TARGETS:
        s = added_graph_features[target].dropna()

        rows.append(
            {
                "target": target,
                "count": len(s),
                "missing": added_graph_features[target].isna().sum(),
                "min": s.min(),
                "max": s.max(),
                "mean": s.mean(),
                "std_ddof0": s.std(ddof=0),
                "std_ddof1": s.std(ddof=1),
                "n_unique": s.nunique(),
                "zero_count": (s == 0).sum(),
            }
        )

    result = pd.DataFrame(rows)

    context.add_output_metadata(
        {
            "n_targets": len(TARGETS),
            "preview": result.head(10).to_markdown(index=False),
        }
    )

    return result