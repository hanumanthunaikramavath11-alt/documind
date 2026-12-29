"""Capture genuine DocuMind UI screenshots and add a README gallery.

Run from your DocuMind repository with its existing Python environment:
    python scripts/capture_demo.py
Optional: --profile offline (clearly labelled extractive demo)
          --update-readme-only (after saving the five PNGs manually)
          --check-only (exercise real HTTP endpoints without a browser)
No existing document index or production source is modified.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time

import httpx

GALLERY = [
    ("01-upload.png", "PDF upload and indexing", "Two original sample handbooks uploaded through the real DocuMind API and displayed in the document library."),
    ("02-citations.png", "Evidence-grounded question answering", "Battery capacity with the highlighted source quotation and a physical page citation."),
    ("03-comparison.png", "Multi-document comparison", "Compare operating time per charge, with evidence from both handbooks."),
    ("04-verification.png", "Claim verification", "Check a factual claim against the selected source documents."),
    ("05-refusal.png", "Insufficient-evidence refusal", "Refuse a question that cannot be answered from the selected documents."),
]
START = "<!-- documind-demo:start -->"
END = "<!-- documind-demo:end -->"

def repo_root():
    for p in (Path.cwd(), Path(__file__).resolve().parent.parent):
        if (p / "frontend/app.py").is_file() and (p / "documind/api.py").is_file():
            return p
    raise SystemExit("Run this script inside the DocuMind repository.")

def png_size(path: Path):
    with path.open("rb") as f:
        header = f.read(24)
    if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Not a PNG: {path}")
    return struct.unpack(">II", header[16:24])

def gallery_markdown(profile):
    label = ("standard profile (local Qwen and neural retrieval)" if profile == "standard"
             else "offline profile (hash embeddings and extractive answers; not Qwen)")
    lines = [START, "## Application demo", "",
             f"Actual local DocuMind screenshots using the two fictional sample handbooks, {label}. "
             "These are illustrative examples, not aggregate benchmark results.", ""]
    for file, title, desc in GALLERY:
        lines.extend([f"### {title}", "", desc, "", f"![{title}](docs/screenshots/{file})", ""])
    lines += [END, ""]
    return "\n".join(lines)

def update_readme(root, profile):
    out = root / "docs/screenshots"
    for file, _, _ in GALLERY:
        path = out / file
        if not path.is_file():
            raise RuntimeError(f"Missing screenshot: {path.relative_to(root)}")
        w, h = png_size(path)
        if w < 600 or h < 350:
            raise RuntimeError(f"Screenshot too small: {file} ({w}x{h})")
    readme = root / "README.md"
    text = readme.read_text(encoding="utf-8")
    gallery = gallery_markdown(profile)
    if START in text and END in text:
        a = text.index(START)
        b = text.index(END, a) + len(END)
        updated = text[:a] + gallery.rstrip() + text[b:]
    elif START in text or END in text:
        raise RuntimeError("Incomplete gallery markers in README; review them before updating.")
    else:
        anchor = "\n## Features\n"
        if anchor in text:
            updated = text.replace(anchor, "\n" + gallery + anchor, 1)
        else:
            updated = text.rstrip() + "\n\n" + gallery
    readme.write_text(updated, encoding="utf-8")
    print("README gallery updated. Review the images before committing.")

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

def wait_http(url, proc, wait=180):
    end = time.monotonic() + wait
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"A demo process stopped before {url} became ready.")
        try:
            with httpx.Client(timeout=3, trust_env=False) as client:
                if client.get(url).is_success:
                    return
        except httpx.HTTPError:
            pass
        time.sleep(.5)
    raise RuntimeError(f"Timed out waiting for {url}")

def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

@contextmanager
def demo_servers(root, tmp, profile, with_ui):
    api_port = free_port()
    base = f"http://127.0.0.1:{api_port}"
    env = os.environ.copy()
    env.update({"DOCUMIND_PROFILE": profile, "DOCUMIND_DATA_DIR": str(tmp / "index"),
                "DOCUMIND_API_URL": base, "DOCUMIND_UI_TIMEOUT": "300"})
    api_log = tmp / "api.log"
    ui_log = tmp / "ui.log"
    processes = []
    handles = []
    try:
        f = api_log.open("w")
        handles.append(f)
        api = subprocess.Popen([sys.executable, "-m", "uvicorn", "documind.api:app",
                                "--host", "127.0.0.1", "--port", str(api_port), "--workers", "1"],
                               cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT)
        processes.append(api)
        wait_http(base + "/health", api)
        ui_url = None
        if with_ui:
            ui_port = free_port()
            ui_url = f"http://127.0.0.1:{ui_port}"
            f = ui_log.open("w")
            handles.append(f)
            ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "frontend/app.py",
                                   "--server.address", "127.0.0.1", "--server.port", str(ui_port),
                                   "--server.headless", "true", "--browser.gatherUsageStats", "false"],
                                  cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT)
            processes.append(ui)
            wait_http(ui_url + "/_stcore/health", ui)
        yield base, ui_url
    except Exception:
        for f in handles:
            f.flush()
        for p in (api_log, ui_log):
            if p.is_file():
                print(f"\nLast lines of {p.name}:\n" + "\n".join(p.read_text(errors="replace").splitlines()[-14:]),
                      file=sys.stderr)
        raise
    finally:
        for proc in reversed(processes):
            stop(proc)
        for f in handles:
            f.close()

def sample_paths(root):
    result = [root / "sample_data/Aurora_Handbook.pdf", root / "sample_data/Boreal_Handbook.pdf"]
    if not all(p.is_file() for p in result):
        raise RuntimeError("The two original synthetic handbooks are required in sample_data/.")
    return result

def index_sample_pdfs(root, base):
    print("Uploading and indexing the two sample PDFs via DocuMind API...", flush=True)
    with httpx.Client(base_url=base, timeout=300, trust_env=False) as c:
        items = c.post("/documents", files=[
            ("files", (p.name, p.read_bytes(), "application/pdf")) for p in sample_paths(root)
        ]).raise_for_status().json()["results"]
        if len(items) != 2 or not all(i["status"] == "indexed" for i in items):
            raise RuntimeError(f"Demo indexing failed: {items}")
        docs = c.get("/documents").raise_for_status().json()
        if {d["name"] for d in docs} != {p.name for p in sample_paths(root)}:
            raise RuntimeError(f"Incorrect demo document set: {docs}")
    print("Indexed both sample handbooks.", flush=True)

def check_only(root, base):
    index_sample_pdfs(root, base)
    with httpx.Client(base_url=base, timeout=300, trust_env=False) as c:
        for q, compare, required in (
            ("What is the Aurora A2 battery capacity?", False, ["4500 mAh"]),
            ("Compare operating time per charge.", True, ["18 hours", "24 hours"]),
        ):
            result = c.post("/ask", json={"question": q, "compare": compare}).raise_for_status().json()
            assert not result["refused"] and all(v in result["answer"] for v in required), result
            print("PASS:", q)
        result = c.post("/verify", json={"claim": "The Aurora A2 battery capacity is 4500 mAh."}).raise_for_status().json()
        assert result["status"] == "supported", result
        print("PASS: supported claim")
        result = c.post("/ask", json={"question": "What is the population of Argentina?"}).raise_for_status().json()
        assert result["refused"], result
        print("PASS: unsupported question refused")
    print("All endpoint demo checks passed. This mode does not produce screenshots.")

def capture(root, base, url, out, profile):
    try:
        from playwright.sync_api import sync_playwright, expect
    except ImportError as e:
        raise RuntimeError("Install Playwright: python -m pip install playwright") from e
    out.mkdir(parents=True, exist_ok=True)
    expect.set_options(timeout=300_000)
    index_sample_pdfs(root, base)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1600, "height": 1250}, device_scale_factor=1)
            page.set_default_timeout(300_000)
            page.goto(url, wait_until="domcontentloaded")
            expect(page.get_by_text(f"Backend online · {profile} profile"), "Confirm captured profile").to_be_visible()
            expect(page.get_by_role("button", name="Index documents")).to_be_visible()

            def snap(index):
                # Streamlit owns its own scroll container. Ensure the header is visible,
                # but allow evidence below the fold to be captured using a tall viewport.
                page.locator(".hero").scroll_into_view_if_needed()
                page.wait_for_timeout(350)
                path = out / GALLERY[index][0]
                page.screenshot(path=str(path), full_page=True, animations="disabled")
                print(f"Captured {path.name}", flush=True)

            # Documents were actually uploaded through the same HTTP endpoint
            # used by the UI. Render the indexed state rather than racing the
            # browser's asynchronous file-uploader reruns.
            expect(page.get_by_test_id("stMetricValue").nth(0)).to_have_text("2")
            manage = page.get_by_text("Manage indexed documents", exact=True)
            manage.click()
            expect(page.get_by_text("Aurora_Handbook.pdf", exact=True).last).to_be_visible()
            expect(page.get_by_text("Boreal_Handbook.pdf", exact=True).last).to_be_visible()
            snap(0)
            manage.click()

            def clear_chat():
                page.get_by_role("button", name="Clear conversation").click()
                expect(page.get_by_test_id("stChatMessage")).to_have_count(0)

            def ask(q):
                input_box = page.get_by_test_id("stChatInput").locator("textarea")
                expect(input_box).to_be_enabled()
                input_box.fill(q)
                input_box.press("Enter")
                expect(page.get_by_test_id("stChatMessage")).to_have_count(2)
                return page.get_by_test_id("stChatMessage").last

            assistant = ask("What is the Aurora A2 battery capacity?")
            expect(assistant).to_contain_text("4500 mAh")
            expect(assistant).to_contain_text("Aurora_Handbook.pdf")
            expect(assistant.locator("mark").first).to_be_visible()
            snap(1)

            clear_chat()
            compare_label = page.get_by_text("Compare selected documents", exact=True)
            compare_checkbox = page.get_by_test_id("stCheckbox").filter(
                has_text="Compare selected documents"
            ).locator('input[type="checkbox"]')
            compare_label.click()
            expect(compare_checkbox).to_be_checked()
            page.wait_for_timeout(750)
            assistant = ask("Compare operating time per charge.")
            expect(assistant).to_contain_text("18 hours")
            expect(assistant).to_contain_text("24 hours")
            expect(assistant).to_contain_text("Aurora_Handbook.pdf")
            expect(assistant).to_contain_text("Boreal_Handbook.pdf")
            # The first evidence item is expanded by default. Open the second
            # when present so both source passages can be seen together.
            second = assistant.locator("summary").filter(has_text="Evidence 2")
            if second.count():
                second.first.click()
            expect(assistant.locator("mark").first).to_be_visible()
            snap(2)
            clear_chat()
            compare_label.click()
            expect(compare_checkbox).not_to_be_checked()
            page.wait_for_timeout(750)

            page.get_by_role("tab", name="Verify a claim").click()
            page.get_by_placeholder("The battery capacity is 4500 mAh.").fill(
                "The Aurora A2 battery capacity is 4500 mAh."
            )
            page.get_by_role("button", name="Verify evidence").click()
            expect(page.get_by_text("Supported by retrieved evidence", exact=True)).to_be_visible()
            expect(page.locator("mark").first).to_be_visible()
            snap(3)

            page.get_by_role("tab", name="Ask documents").click()
            clear_chat()
            assistant = ask("What is the population of Argentina?")
            expect(assistant).to_contain_text("I could not find sufficient verified evidence")
            snap(4)
        finally:
            browser.close()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=("standard", "offline"), default="standard")
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--check-only", action="store_true")
    actions.add_argument("--update-readme-only", action="store_true")
    args = p.parse_args()
    root = repo_root()
    if args.update_readme_only:
        update_readme(root, args.profile)
        return
    with tempfile.TemporaryDirectory(prefix="documind-demo-") as td:
        tmp = Path(td)
        with demo_servers(root, tmp, args.profile, not args.check_only) as (base, url):
            if args.check_only:
                check_only(root, base)
                return
            # Keep successful captures even if a subsequent UI step fails.
            # README is updated only once all five captures succeed.
            capture(root, base, url, root / "docs/screenshots", args.profile)
        update_readme(root, args.profile)
    print("Five screenshots saved in docs/screenshots/. Open them and review before git add.")

if __name__ == "__main__":
    main()
