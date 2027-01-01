import assert from 'node:assert/strict';
import test from 'node:test';
import { VoiceSelector } from '../../src/components/VoiceSelector.js';
import { VoiceService } from '../../src/services/VoiceService.js';

function element() {
    return {
        listeners: {},
        addEventListener(type, listener) { this.listeners[type] = listener; },
    };
}

function weightField(t) {
    const original = Object.getOwnPropertyDescriptor(globalThis, 'document');
    globalThis.document = { addEventListener() {} };
    t.after(() => original
        ? Object.defineProperty(globalThis, 'document', original)
        : delete globalThis.document);

    const voiceService = new VoiceService();
    voiceService.availableVoices = ['af_heart'];
    voiceService.addVoice('af_heart');

    const selectedVoices = element();
    VoiceSelector.prototype.setupEventListeners.call({
        voiceService,
        updateCreateTagButton() {},
        elements: { voiceSearch: element(), voiceDropdown: element(), voiceOptions: element(), selectedVoices },
    });

    const input = { type: 'number', value: '1', dataset: { voice: 'af_heart' } };
    return {
        input,
        weight: () => voiceService.getSelectedVoiceWeights()[0].weight,
        type(value) {
            input.value = value;
            selectedVoices.listeners.input({ target: input });
        },
        commit: () => selectedVoices.listeners.change?.({ target: input }),
    };
}

test('a half-typed voice weight is not rewritten', (t) => {
    const field = weightField(t);
    // what the browser reports after each key of "0.5"
    for (const value of ['0', '0', '0.5']) {
        field.type(value);
        assert.equal(field.input.value, value);
    }
    assert.equal(field.weight(), 0.5);
});

test('a voice weight is brought into range when it is committed', (t) => {
    const field = weightField(t);

    field.type('25');
    field.commit();
    assert.equal(field.input.value, 10);
    assert.equal(field.weight(), 10);

    field.type('0');
    field.commit();
    assert.equal(field.input.value, 0.1);
    assert.equal(field.weight(), 0.1);
});

test('a voice weight left empty goes back to the one in use', (t) => {
    const field = weightField(t);

    field.type('2.5');
    field.type('');
    field.commit();
    assert.equal(field.input.value, 2.5);
    assert.equal(field.weight(), 2.5);
});
