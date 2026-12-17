from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

from automl_forge.core.processing.registry import ALL_TASKS, ProcessingOption, register

CAT = ("categorical",)
register(
    ProcessingOption(
        "encoding", "onehot", "One-hot", "One 0/1 column per level; rare levels (< 1%) are pooled",
        CAT, ALL_TASKS,
        lambda p, s: OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False),
    )
)  # fmt: skip
register(
    ProcessingOption(
        "encoding", "ordinal", "Ordinal", "One integer per level (implies an order)", CAT, ALL_TASKS,
        lambda p, s: OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1
        ),
    )
)  # fmt: skip
register(
    ProcessingOption(
        "encoding", "target", "Target", "Mean target per level, cross-fitted to avoid leakage", CAT, ALL_TASKS,
        lambda p, s: TargetEncoder(random_state=s),
    )
)  # fmt: skip
