import numpy as np
from sklearn.preprocessing import PowerTransformer

from automl_forge.core.processing.registry import ProcessingOption, register

R = ("regression",)
register(ProcessingOption("target_transform", "none", "None", "", ("all",), R, lambda p, s: None))
register(
    ProcessingOption(
        "target_transform", "log1p", "log(1 + y)", "Model log1p(target); predictions are converted back",
        ("all",), R, lambda p, s: {"func": np.log1p, "inverse_func": np.expm1},
    )
)  # fmt: skip
register(
    ProcessingOption(
        "target_transform", "yeo_johnson", "Yeo-Johnson", "Model a power-transformed target",
        ("all",), R, lambda p, s: {"transformer": PowerTransformer(method="yeo-johnson")},
    )
)  # fmt: skip
