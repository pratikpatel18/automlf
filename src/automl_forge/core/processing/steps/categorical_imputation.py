from sklearn.impute import SimpleImputer

from automl_forge.core.processing.registry import ALL_TASKS, ProcessingOption, register

CAT = ("categorical", "boolean")
MISSING_LEVEL = "__missing__"

register(
    ProcessingOption(
        "categorical_imputation", "most_frequent", "Most frequent", "Fill gaps with the commonest level",
        CAT, ALL_TASKS, lambda p, s: SimpleImputer(strategy="most_frequent", keep_empty_features=True),
    )
)  # fmt: skip
register(
    ProcessingOption(
        "categorical_imputation", "constant_missing", "Own level", f'Fill gaps with "{MISSING_LEVEL}"',
        ("categorical",), ALL_TASKS,
        lambda p, s: SimpleImputer(strategy="constant", fill_value=MISSING_LEVEL, keep_empty_features=True),
    )
)  # fmt: skip
