"""README screenshots of the dashboard (docs/screenshots/*.png), taken with the installed Edge.

    pip install "playwright>=1.45,<2"          # no browser download: channel="msedge"
    python -m scripts.screenshots --email you@example.com --password ...

Needs a signed-up user whose newest job has finished (and, for the Deployments shot, a deployment).
"""

import argparse
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"


def settle(page: Page, wait: float = 3.0) -> None:
    """Streamlit renders in steps: wait for the running indicator to go, then a moment more."""
    page.wait_for_load_state("networkidle")
    deadline = time.time() + 60
    while time.time() < deadline and page.locator('[data-testid="stStatusWidget"]').count():
        time.sleep(0.5)
    time.sleep(wait)


def shot(page: Page, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(OUT / f"{name}.png"), full_page=False)
    print("wrote", OUT / f"{name}.png")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--email", required=True)
    ap.add_argument("--password", required=True)
    args = ap.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        page.goto(args.url)
        settle(page)
        page.get_by_label("Email").first.fill(args.email)
        page.get_by_label("Password").first.fill(args.password)
        page.get_by_role("button", name="Sign in").click()
        settle(page)

        def go(link: str) -> None:
            # pages keep the session only when reached from inside the app: use the sidebar links
            page.get_by_role("link", name=link).first.click()
            settle(page, 2)

        def choose(label: str, option: str) -> None:
            # Streamlit's select is a combobox: type to filter, Enter picks the first match
            page.locator('[data-testid="stSelectbox"]').filter(has_text=label).first.click()
            page.keyboard.type(option)
            page.keyboard.press("Enter")
            settle(page, 2)

        go("Datasets")
        choose("Dataset", "telco_churn")
        page.get_by_role("tab", name="Explore").click()
        settle(page, 6)
        shot(page, "datasets")

        go("New Job")
        choose("Dataset", "telco")
        choose("What do you want to predict?", "Churn")
        page.get_by_role("tab", name="9 Review & run").click()
        settle(page, 1)
        page.get_by_role("button", name="Check the plan").click()
        settle(page, 4)
        shot(page, "new_job")

        go("Results")  # opens the newest job
        page.get_by_text("Leaderboard", exact=True).first.click()
        settle(page, 5)
        shot(page, "results")

        go("Deployments")
        page.get_by_role("button", name="Make a drift report").click()
        settle(page, 8)
        page.get_by_text("Open the full report").scroll_into_view_if_needed()
        shot(page, "deployments")
        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
