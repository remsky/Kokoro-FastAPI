import assert from 'node:assert/strict';
import test from 'node:test';

const { config } = await import('../../src/config.js');

// config is a shared singleton other tests build URLs from
function restoreGlobalsAfter(t) {
    const { window, fetch } = globalThis;
    const saved = { ...config };
    t.after(() => {
        globalThis.window = window;
        globalThis.fetch = fetch;
        Object.assign(config, saved);
    });
}

function servedAt(pathname, fetchImpl = async () => ({ ok: false })) {
    globalThis.window = { location: { pathname } };
    globalThis.fetch = fetchImpl;
}

test('the root path is whatever comes before the player directory', (t) => {
    restoreGlobalsAfter(t);
    for (const [pathname, rootPath] of [
        ['/web/', ''],
        ['/web', ''],
        ['/web/index.html', ''],
        ['/kokoro/web/', '/kokoro'],
        ['/kokoro/web', '/kokoro'],
        ['/kokoro/tts/web/index.html', '/kokoro/tts']
    ]) {
        servedAt(pathname);
        config.detectRootPath();
        assert.equal(config.rootPath, rootPath, pathname);
    }
});

test('a root path that itself starts with /web is kept whole', (t) => {
    restoreGlobalsAfter(t);
    for (const [pathname, rootPath] of [
        ['/webui/web/', '/webui'],
        ['/apps/websynth/web/index.html', '/apps/websynth'],
        ['/web/web/', '/web']
    ]) {
        servedAt(pathname);
        config.detectRootPath();
        assert.equal(config.rootPath, rootPath, pathname);
    }
});

test('behind a /webui proxy the API calls keep the prefix', async (t) => {
    restoreGlobalsAfter(t);
    const requested = [];
    servedAt('/webui/web/', async (url) => {
        requested.push(url);
        return url === '/webui/web/config'
            ? { ok: true, json: async () => ({ root_path: '/webui', version: 'test' }) }
            : { ok: false };
    });

    await config.initialize();

    assert.deepEqual(requested, ['/webui/web/config']);
    assert.equal(await config.getApiUrl('/v1/audio/voices'), '/webui/v1/audio/voices');
});
