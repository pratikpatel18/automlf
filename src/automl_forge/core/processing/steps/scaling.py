from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from automl_forge.core.processing.registry import ALL_TASKS, ProcessingOption, register

NUM = ("numeric",)
for value, label, build in [
    ("none", "None", lambda p, s: None),
    ("standard", "Standard", lambda p, s: StandardScaler()),
    ("minmax", "Min-max", lambda p, s: MinMaxScaler()),
    ("robust", "Robust", lambda p, s: RobustScaler()),
]:
    register(
        ProcessingOption("scaling", value, label, f"Scale numbers: {label}", NUM, ALL_TASKS, build)
    )
