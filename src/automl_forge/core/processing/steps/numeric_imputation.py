from sklearn.impute import KNNImputer, MissingIndicator, SimpleImputer

from automl_forge.core.processing.registry import ALL_TASKS, ProcessingOption, register

NUM = ("numeric",)


def _simple(strategy: str, **kw):  # type: ignore[no-untyped-def]
    return lambda params, seed: SimpleImputer(strategy=strategy, keep_empty_features=True, **kw)


for value, label, build in [
    ("mean", "Mean", _simple("mean")),
    ("median", "Median", _simple("median")),
    ("most_frequent", "Most frequent", _simple("most_frequent")),
    ("constant_zero", "Constant 0", _simple("constant", fill_value=0)),
    ("knn", "KNN (k=5)", lambda p, s: KNNImputer(n_neighbors=5, keep_empty_features=True)),
]:
    register(
        ProcessingOption(
            "numeric_imputation",
            value,
            label,
            f"Fill missing numbers: {label}",
            NUM,
            ALL_TASKS,
            build,
        )
    )

register(
    ProcessingOption(
        "missing_indicators", "on", "Add missing-value flags", "One 0/1 column per column that had gaps",
        NUM, ALL_TASKS, lambda p, s: MissingIndicator(features="missing-only"),
    )
)  # fmt: skip
register(
    ProcessingOption("missing_indicators", "off", "No flags", "", NUM, ALL_TASKS, lambda p, s: None)
)
