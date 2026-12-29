"""Draw the README from the browser renderer and the actual paired decisions.

Requires Playwright and Chrome. GIF output also uses a local ffmpeg executable
or the optional imageio-ffmpeg package. No public web server is needed.
"""

import argparse
import functools
import shutil
import subprocess
import tempfile
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

from examples.hopper import compare

ROOT = Path(__file__).resolve().parents[1]


class Serve(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def panel(page, selector):
    """Start each capture at a whole pixel, independent of earlier figures."""
    view = page.locator(selector)
    view.evaluate("node => { document.body.prepend(node); window.scrollTo(0, 0); }")
    return view


def animation(page, target, element, frame, count):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        from imageio_ffmpeg import get_ffmpeg_exe

        ffmpeg = get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as d:
        directory = Path(d)
        screen = panel(page, element)
        for n in range(count):
            page.evaluate(frame, n)
            screen.screenshot(path=directory / f"{n:03d}.png")
        # Fixed palette and ordered dithering keep a static pond still. Two
        # longer frames give a reader time to see the start and the outcome.
        subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-framerate",
                "20",
                "-i",
                str(directory / "%03d.png"),
                "-filter_complex",
                r"setpts=PTS+if(gt(N\,0)\,14\,0),split[a][b];[a]palettegen=max_colors=256[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                "-fps_mode",
                "vfr",
                "-loop",
                "0",
                "-final_delay",
                "195",
                "-y",
                str(target),
            ],
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movie", action="store_true")
    parser.add_argument("--forest", action="store_true")
    parser.add_argument("--warning", action="store_true")
    parser.add_argument("--flock", action="store_true")
    parser.add_argument(
        "--out", type=Path, help="Collect all figures and the cover in one folder"
    )
    args = parser.parse_args()
    out = args.out or ROOT / "results/guide"
    cover = args.out or ROOT / "docs"
    out.mkdir(exist_ok=True, parents=True)
    serve = functools.partial(Serve, directory=str(ROOT))
    with (
        ThreadingHTTPServer(("127.0.0.1", 0), serve) as server,
        sync_playwright() as driver,
    ):
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/tools/guide.html"
        browser = driver.chromium.launch(executable_path=shutil.which("google-chrome"))
        page = browser.new_page(
            viewport={"width": 1000, "height": 1750}, device_scale_factor=2
        )
        page.on("pageerror", lambda e: print("error", e))
        page.goto(url, wait_until="networkidle")
        page.wait_for_function("!!window.showFrame")
        page.evaluate("drawHopper", compare())
        page.evaluate("drawBodies")
        page.evaluate("drawInheritance")
        page.evaluate("drawDetour")
        page.evaluate("drawHazel")
        page.evaluate("drawEngine")
        page.evaluate("drawCodeMap")
        page.evaluate("drawTraining")
        page.evaluate("drawEndocrine")
        page.evaluate("drawSight")
        names = (
            "organism",
            "brain",
            "hopper",
            "family",
            "bodies",
            "inheritance",
            "detour",
            "hazel",
            "engine",
            "code-map",
            "swim",
            "endocrine",
            "sight",
        )
        for name in names:
            panel(page, "#" + name).screenshot(path=out / f"{name}.png")
        panel(page, "#poster").screenshot(path=cover / "forest.jpg", quality=91)
        # Use the same measured values and drawings for phone-width readers.
        page.add_style_tag(path=ROOT / "tools/narrow-guide.css")
        page.add_script_tag(path=ROOT / "tools/narrow-guide.js")
        page.evaluate("document.fonts.ready")
        (out / "narrow").mkdir(exist_ok=True)
        for name in names:
            figure = panel(page, "#" + name + ".stack")
            # Avoid including a sliver of the next diagram after a fractional line height.
            figure.evaluate(
                "f => f.style.height = Math.ceil(f.getBoundingClientRect().height) + 'px'"
            )
            if not figure.evaluate(
                "f => f.scrollWidth <= f.clientWidth + 1 && f.scrollHeight <= f.clientHeight + 1"
            ):
                raise ValueError(f"Clipped diagram on mobile: {name}")
            figure.screenshot(path=out / "narrow" / f"{name}.png")
        editor = browser.new_page(
            viewport={"width": 1250, "height": 1500},
            device_scale_factor=2,
            reduced_motion="reduce",
        )
        editor.goto(
            f"http://127.0.0.1:{server.server_port}/docs/build.html",
            wait_until="networkidle",
        )
        editor.wait_for_function('document.getElementById("step").value === "4"')
        for size, directory in ((1250, out), (410, out / "narrow")):
            editor.set_viewport_size({"width": size, "height": 1500})
            editor.evaluate(
                "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
            )
            for name, selector in (("build", ".work"), ("draw", "#chance")):
                editor.locator(selector).screenshot(path=directory / f"{name}.png")
        editor.close()
        if args.movie or args.flock or args.forest or args.warning:
            movie = browser.new_page(viewport={"width": 960, "height": 490})
            movie.goto(url, wait_until="networkidle")
            movie.wait_for_function("!!window.showGroup")
            if args.forest:
                movie.evaluate("drawDetour")
                animation(movie, out / "forest.gif", "#forest", "n=>showForest(n)", 121)
            if args.movie:
                animation(
                    movie,
                    out / "one-bite.gif",
                    "#movie",
                    "n=>showFrame(n*0.4)",
                    99,
                )
            if args.warning:
                movie.evaluate("prepareWarning")
                animation(
                    movie,
                    out / "warning.gif",
                    "#warning",
                    "n=>showWarning(n)",
                    222,
                )
            if args.flock:
                animation(
                    movie, out / "flock.gif", "#flock", "n=>showGroup(n*0.8)", 121
                )
        browser.close()
        server.shutdown()


if __name__ == "__main__":
    main()
