from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from automl_forge.core.processing.registry import ALL_TASKS, ProcessingOption, register

NUM = ("numeric",)
for value, label, about, build in [
    ("standard", "Standard", "Mean 0 and standard deviation 1", lambda p, s: StandardScaler()),
    ("minmax", "Min-max", "Between 0 and 1", lambda p, s: MinMaxScaler()),
    ("robust", "Robust", "By median and quartiles, so outliers matter less",
     lambda p, s: RobustScaler()),
    ("none", "None", "Leave numbers as they are", lambda p, s: None),
]:  # fmt: skip
    register(ProcessingOption("scaling", value, label, about, NUM, ALL_TASKS, build))
