"use strict";

// Mixes the microphone to one channel, brings it to 16 kHz and hands it over as PCM16 in blocks of 80 ms. Any message
// from the page sends the rest and then "end", so that nothing of the last word is lost when the button is let go.
const RATE = 16000;
const BLOCK = 1280;

class Recorder extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / RATE; // 1 when the browser already gives 16 kHz.
    this.sum = 0;
    this.weight = 0;
    this.block = new Int16Array(BLOCK);
    this.filled = 0;
    this.port.onmessage = () => {
      if (this.filled) this.port.postMessage(this.block.slice(0, this.filled).buffer);
      this.filled = 0;
      this.port.postMessage("end");
    };
  }

  put(value) {
    this.block[this.filled] = Math.max(-1, Math.min(1, value)) * 32767;
    this.filled += 1;
    if (this.filled === BLOCK) {
      this.port.postMessage(this.block.slice().buffer);
      this.filled = 0;
    }
  }

  process(inputs) {
    const channels = inputs[0];
    if (!channels || !channels.length) return true;
    for (let frame = 0; frame < channels[0].length; frame += 1) {
      let value = 0;
      for (const channel of channels) value += channel[frame];
      value /= channels.length;
      if (this.ratio === 1) {
        this.put(value);
        continue;
      }
      // The average over the time one 16 kHz sample takes; a frame on the border counts for both sides in parts.
      const room = this.ratio - this.weight;
      if (room > 1) {
        this.sum += value;
        this.weight += 1;
      } else {
        this.put((this.sum + value * room) / this.ratio);
        this.sum = value * (1 - room);
        this.weight = 1 - room;
      }
    }
    return true;
  }
}

registerProcessor("recorder", Recorder);
