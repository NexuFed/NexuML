// Verify remote video, not just HTTP, signaling, or a changing browser canvas.
const { chromium } = require("playwright-core");

async function main() {
  const browser = await chromium.launch({ args: ["--autoplay-policy=no-user-gesture-required"] });
  try {
    const page = await browser.newPage();
    const deadline = Date.now() + 180_000;
    for (;;) {
      try {
        await page.goto("http://127.0.0.1:8210/");
        await page.waitForFunction(() => {
          const v = document.querySelector("video");
          return v?.srcObject instanceof MediaStream && v.videoWidth > 0 &&
            v.getVideoPlaybackQuality().totalVideoFrames > 2;
        }, undefined, {timeout: 20000});
        break;
      } catch (error) {
        if (Date.now() >= deadline) throw error;
        await new Promise(resolve => setTimeout(resolve, 1000));
      }
    }
    const proof = await page.evaluate(async () => {
      const v = document.querySelector("video");
      const frame = () => new Promise(resolve => v.requestVideoFrameCallback((_, m) =>
        resolve({count: m.presentedFrames, time: m.mediaTime})));
      const first = await frame(), next = await frame();
      const c = document.createElement("canvas");
      c.width = 96; c.height = 54;
      const ctx = c.getContext("2d");
      ctx.drawImage(v, 0, 0, c.width, c.height);
      const pixels = ctx.getImageData(0, 0, c.width, c.height).data;
      const shades = new Set();
      for (let i = 0; i < pixels.length; i += 4) shades.add(pixels[i] >> 3);
      if (next.count <= first.count || next.time <= first.time || shades.size < 5 ||
          v.srcObject.getVideoTracks()[0]?.readyState !== "live") throw Error("No live editor video");
      return {first, next, width: v.videoWidth, height: v.videoHeight, shades: shades.size};
    });
    console.log("Decoded Isaac editor", JSON.stringify(proof));
  } finally { await browser.close(); }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
