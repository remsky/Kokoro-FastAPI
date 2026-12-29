---
name: web-contrib
description: "Contributing to the Kokoro-FastAPI web player: vanilla JS constraints, MSE/audio gotchas, unit and e2e test setup. Use when changing anything under web/."
---

Read [AGENTS.md](../../../AGENTS.md) and [CONTRIBUTING.md](../../../CONTRIBUTING.md) first. They contain the house rules.

# Web player contributions

The player is plain JavaScript modules, with no framework and no build step. The API serves the files in `web/` as they are, at `/web`.

## Playback

`web/src/services/AudioService.js` controls playback. It picks one of two paths, and any playback change must keep both working:

- `services/audio/MsePipeline.js` plays mp3 while it downloads. It uses Media Source Extensions (MSE), a browser API that accepts audio in pieces.
- `services/audio/BlockLoader.js` downloads the whole file, then plays it. It handles the other formats, and browsers that do not support mp3 in MSE (Firefox).

Two rules for the MSE path:

- Keep the buffer limited. It removes old audio on purpose, because playback crashed after about 10 minutes when the buffer could grow without a limit.
- Do not swap the audio source in the middle of playback. When a stream is complete, the player swaps to the full file on the server, so that seeking and the total time work (`canSwapToFileSource`, `swapToFileSource`). It swaps only at a natural break: the end of playback, a pause, a seek, or when read-along starts before the total time is known (`components/ReadAlong.js`).

## Standard patterns

Popup menus (`role="menu"`) must work from the keyboard:

- The up and down arrows move through the items and wrap at the ends.
- Escape closes the menu and returns focus to the button that opened it.
- The menu closes when focus leaves it.
- If the keyboard opened the menu, the first item gets focus.

Copy an existing menu for a new one. The markup is in `web/index.html`: `#cast-menu` uses `popover="manual"`, and `#download-menu` uses the `hidden` attribute. The handlers are in `components/VoiceSelector.js` and `App.js`.

Other patterns:

- To download a file, call `App.triggerDownload(url, name)`. Do not create your own link and click it.
- To close something on an outside click, use `closeOnOutsidePress` from `dismiss.js`.
- If you do not wait for a promise, give it a `.catch` that shows the error with `showStatus`.
- For a settings checkbox, copy `.autoplay-toggle` from `player.css`, and its rule in the mobile media query. Do not add a `:hover` style or an `accent-color`. `:root` in `base.css` sets the color.
- Pass request values to services as arguments (`buildRequestBody(..., responseFormat)`). Read a control once in the caller, and do not read it again inside the service.

## Testing

Unit tests run with `npm run test:web`. Put new test files in `web/tests/unit/` and import them in `web/tests/unit/index.test.mjs`. A file that is not imported there does not run.

E2e tests run with `npm run test:e2e`:

- Playwright starts its own static server on port 4173, so you do not need a TTS server.
- `mockApi(page)` from `fixtures/mock-api.mjs` replaces the two API calls that the page makes at startup.
- The Chromium that comes with Playwright cannot play mp3, and CI has only that one. `long-playback.spec.mjs` uses a mock `MediaSource` for this reason. To test real MSE playback, launch system Chrome with `channel: 'chrome'`, and skip the test if Chrome is not installed.

To try a change against a real server, use the cpu or gpu compose file. Both mount `web/` into the container, so you see an edit when you reload the page. The rocm compose file does not have that mount, so add it yourself.

Before you commit, compare the change with [modern-web-guidance](https://developer.chrome.com/docs/modern-web-guidance) for current HTML, CSS, JS and accessibility patterns.
