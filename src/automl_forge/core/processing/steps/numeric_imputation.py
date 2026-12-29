from sklearn.impute import KNNImputer, MissingIndicator, SimpleImputer

from automl_forge.core.processing.registry import ALL_TASKS, ProcessingOption, register

NUM = ("numeric",)


def _simple(strategy: str, **kw):  # type: ignore[no-untyped-def]
    return lambda params, seed: SimpleImputer(strategy=strategy, keep_empty_features=True, **kw)


for value, label, about, build in [
    ("mean", "Mean", "The average of the column", _simple("mean")),
    ("median", "Median", "The middle value; outliers do not move it", _simple("median")),
    ("most_frequent", "Most frequent", "The commonest value", _simple("most_frequent")),
    ("constant_zero", "Constant 0", "Always 0", _simple("constant", fill_value=0)),
    ("knn", "KNN (k=5)", "The average of the 5 most similar rows; slower",
     lambda p, s: KNNImputer(n_neighbors=5, keep_empty_features=True)),
]:  # fmt: skip
    register(ProcessingOption("numeric_imputation", value, label, about, NUM, ALL_TASKS, build))

register(
    ProcessingOption(
        "missing_indicators", "on", "Add missing-value flags", "One 0/1 column per column that had gaps",
        NUM, ALL_TASKS, lambda p, s: MissingIndicator(features="missing-only", error_on_new=False),
    )
)  # fmt: skip
register(
    ProcessingOption("missing_indicators", "off", "No flags", "", NUM, ALL_TASKS, lambda p, s: None)
)
