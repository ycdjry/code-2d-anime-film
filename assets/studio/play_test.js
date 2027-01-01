// node play_test.js film.html shots/film     plays the page in a real browser: autoplay, click for sound, pause, the end, once more
const { chromium } = require('playwright');
(async () => {
  const f = require('path').resolve(process.argv[2]), out = process.argv[3] || '/tmp/play', b = await chromium.launch({ args: ['--autoplay-policy=user-gesture-required'] }), p = await b.newPage({ viewport: { width: 1280, height: 720 } }), er = [];
  p.on('pageerror', e => er.push('pageerror ' + e.message)); p.on('console', m => m.type() === 'error' && er.push('console ' + m.text()));
  const st = () => p.evaluate(() => { const v = document.querySelector('#v'); return { t: +v.currentTime.toFixed(2), d: +v.duration.toFixed(2), paused: v.paused, muted: v.muted, ended: v.ended, w: v.videoWidth, h: v.videoHeight, hint: document.querySelector('#hint').textContent, err: v.error && v.error.message }; });
  const must = (ok, what, s) => { console.log((ok ? 'ok    ' : 'FAULT ') + what, JSON.stringify(s)); if (!ok) process.exitCode = 1; return s; };
  const t0 = Date.now(); await p.goto('file://' + f); await p.waitForFunction(() => document.querySelector('#v').readyState >= 2 || document.querySelector('#v').error, null, { timeout: 60000 }); console.log('ready after', Date.now() - t0, 'ms');
  let s; await p.waitForTimeout(1500); s = await st(); must(!s.paused && s.muted && s.t > .3, 'plays by itself, silent', s); await p.screenshot({ path: out + '_a.png' });
  await p.mouse.click(640, 360); await p.waitForTimeout(900); s = await st(); must(!s.muted && !s.paused && s.t < 2.5, 'first click: sound, from the start', s); await p.screenshot({ path: out + '_b.png' });
  await p.mouse.click(640, 360); await p.waitForTimeout(300); s = await st(); must(s.paused, 'click: pause', s); await p.mouse.click(640, 360);
  await p.evaluate(() => { const v = document.querySelector('#v'); v.currentTime = v.duration - .4; }); await p.waitForTimeout(1800); s = await st(); must(s.ended, 'the end', s); await p.screenshot({ path: out + '_c.png' });
  await p.mouse.click(640, 360); await p.waitForTimeout(700); s = await st(); must(!s.paused && s.t < 2, 'once more', s); must(!er.length, 'no errors', er); await b.close();
})();
