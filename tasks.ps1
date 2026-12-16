param([Parameter(Position = 0)][string]$Task = "help")

switch ($Task) {
    "lint"    { ruff check .; ruff format --check .; mypy }
    "fmt"     { ruff check --fix .; ruff format . }
    "test"    { pytest -m "not integration and not e2e and not slow" }
    "leakage" { pytest -m leakage }
    "up"      { docker compose up -d --build }
    "down"    { docker compose down }
    "logs"    { docker compose logs -f }
    "migrate" { docker compose exec api alembic upgrade head }
    default   { "Usage: .\tasks.ps1 lint|fmt|test|leakage|up|down|logs|migrate" }
}
