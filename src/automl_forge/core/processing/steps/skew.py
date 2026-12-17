from sklearn.preprocessing import PowerTransformer

from automl_forge.core.processing.registry import ALL_TASKS, ProcessingOption, register

NUM = ("numeric",)
register(ProcessingOption("skew_transform", "none", "None", "", NUM, ALL_TASKS, lambda p, s: None))
register(
    ProcessingOption(
        "skew_transform", "yeo_johnson", "Yeo-Johnson", "Make skewed columns (|skew| > 1) more symmetric",
        NUM, ALL_TASKS, lambda p, s: PowerTransformer(method="yeo-johnson", standardize=False),
    )
)  # fmt: skip
