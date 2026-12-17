from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

from automl_forge.core.processing.registry import CLASSIFICATION, ProcessingOption, register

C = CLASSIFICATION
register(
    ProcessingOption("imbalance", "none", "None", "No rebalancing", ("all",), C, lambda p, s: None)
)
register(
    ProcessingOption(
        "imbalance", "class_weight", "Class weights", "Weight classes inversely to their size",
        ("all",), C, lambda p, s: None,  # applied to the estimator, not a pipeline step
    )
)  # fmt: skip
register(
    ProcessingOption(
        "imbalance", "smote", "SMOTE", "Synthesize minority rows (training folds only)", ("all",), C,
        lambda p, s: SMOTE(random_state=s, k_neighbors=max(1, min(5, p.get("minority_in_fold", 6) - 1))),
    )
)  # fmt: skip
register(
    ProcessingOption(
        "imbalance", "undersample", "Undersample", "Drop majority rows (training folds only)",
        ("all",), C, lambda p, s: RandomUnderSampler(random_state=s),
    )
)  # fmt: skip
