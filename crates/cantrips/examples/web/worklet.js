// Runs the compressor and the limiter on the browser's audio thread.
class CantripsProcessor extends AudioWorkletProcessor {
  constructor({ processorOptions: { wasm, settings } }) {
    super();
    this.wasm = new WebAssembly.Instance(new WebAssembly.Module(wasm)).exports;
    if (!this.wasm.start(sampleRate)) throw new Error(`${sampleRate} Hz is not supported`);
    this.change(settings);
    this.port.onmessage = ({ data }) => this.change(data);
    this.clear();
  }

  change(settings) {
    this.settings = settings;
    this.wasm.set(settings.threshold, settings.ratio, settings.ceiling);
  }

  clear() {
    this.meters = { compression: 0, limiting: 0, peak: 0 };
    this.frames = 0;
  }

  process([input], [output]) {
    const { wasm, meters, settings } = this;
    const frames = output[0].length;
    const channel = (c) => new Float32Array(wasm.memory.buffer, wasm.buffer(c), frames);
    for (let c = 0; c < 2; c++) {
      const source = input[c] ?? input[0];
      if (source) channel(c).set(source);
      else channel(c).fill(0);
    }
    wasm.process(frames, settings.compress, settings.limit);
    for (let c = 0; c < 2; c++) {
      output[c].set(channel(c));
      for (const x of output[c]) meters.peak = Math.max(meters.peak, Math.abs(x));
    }
    if (settings.compress) meters.compression = Math.max(meters.compression, wasm.compression());
    if (settings.limit) meters.limiting = Math.max(meters.limiting, wasm.limiting());

    // Send the meters 20 times a second.
    this.frames += frames;
    if (this.frames >= sampleRate / 20) {
      this.port.postMessage(meters);
      this.clear();
    }
    return true;
  }
}
registerProcessor('cantrips', CantripsProcessor);
