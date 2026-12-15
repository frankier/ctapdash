"""Capture canvas readback before any WebGL activity, then check the display itself."""

import subprocess
import time
from pathlib import Path
from io import BytesIO

from PIL import Image
from selenium import webdriver


def diagnostics():
    subprocess.run(
        [
            "/usr/bin/log",
            "show",
            "--last",
            "2m",
            "--style",
            "compact",
            "--predicate",
            """(process CONTAINS "WebKit" OR process == "Safari" OR process == "kernel" AND eventMessage CONTAINS[c] "deny" OR process == "sandboxd") AND
        (eventMessage CONTAINS[c] "IOSurface" OR eventMessage CONTAINS[c] "ImageBuffer" OR eventMessage CONTAINS[c] "GraphicsContext" OR
        eventMessage CONTAINS[c] "RenderingBackend" OR eventMessage CONTAINS[c] "CGContext" OR eventMessage CONTAINS[c] "GPUProcessProxy::didBecome" OR eventMessage CONTAINS[c] "accelerat")""",
        ],
        check=False,
    )


def test_storage():
    with webdriver.Safari() as browser:
        browser.get("about:blank")
        print(
            "PROBE storage",
            browser.execute_script("""
        document.body.style="margin:0;background:blue"
        const result=[]
        for(const frequent of [false,true]){
          const c=document.createElement("canvas")
          c.width=c.height=128
          document.body.appendChild(c)
          const ctx=c.getContext("2d",{willReadFrequently:frequent})
          ctx.fillStyle="red"
          ctx.fillRect(0,0,128,128)
          try {result.push(ctx.getImageData(0,0,1,1).data[0])}catch(e){result.push(String(e))}
        }
        return [innerWidth,innerHeight,result]
        """),
            flush=True,
        )
        time.sleep(1)
        image = Image.open(BytesIO(browser.get_screenshot_as_png()))
        print(
            "PROBE visible",
            image.size,
            [image.getpixel((x, 50)) for x in (50, 180, 300)],
            flush=True,
        )
        diagnostics()
        print("PROBE starting copies", flush=True)
        print(
            "PROBE copies",
            browser.execute_script(Path("tests/e2e/focus.js").read_text(), "direct", 3),
            flush=True,
        )
        time.sleep(1)
        print(
            "PROBE lost",
            browser.execute_script("return [lost,gl.isContextLost()]"),
            flush=True,
        )
