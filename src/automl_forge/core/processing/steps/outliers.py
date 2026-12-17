from automl_forge.core.processing.registry import ALL_TASKS, ProcessingOption, register
from automl_forge.core.transformers.winsorizer import Winsorizer
from automl_forge.core.transformers.zscore_capper import ZScoreCapper

NUM = ("numeric",)
register(
    ProcessingOption(
        "outliers", "none", "None", "Leave outliers as they are", NUM, ALL_TASKS, lambda p, s: None
    )
)
register(
    ProcessingOption(
        "outliers", "iqr_cap", "IQR cap", "Clip to 1.5×IQR beyond the quartiles (rows are kept)",
        NUM, ALL_TASKS, lambda p, s: Winsorizer(1.5),
    )
)  # fmt: skip
register(
    ProcessingOption(
        "outliers", "zscore_cap", "z-score cap", "Clip to mean ± 3σ (rows are kept)",
        NUM, ALL_TASKS, lambda p, s: ZScoreCapper(3.0),
    )
)  # fmt: skip
