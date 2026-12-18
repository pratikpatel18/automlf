import subprocess
import sys
import textwrap

CODE = textwrap.dedent(
    """
    import threading
    from automl_forge.core.processing import registry

    errors = []
    barrier = threading.Barrier(8)

    def worker():
        barrier.wait()
        try:
            registry.get("numeric_imputation", "mean")
        except Exception as exc:
            errors.append(repr(exc))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    print(errors)
    """
)


def test_a_cold_processing_registry_is_safe_to_use_from_many_threads():
    # fresh interpreter: the registry must be cold, which it never is inside the test process
    for _ in range(5):
        out = subprocess.run(
            [sys.executable, "-c", CODE], capture_output=True, text=True, check=True
        )
        assert out.stdout.strip() == "[]", out.stdout
