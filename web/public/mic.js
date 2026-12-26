// Runs on the audio thread. Sends mono samples in blocks of about a tenth of a second and keeps nothing.
class Mic extends AudioWorkletProcessor {
  constructor() {
    super()
    this.block = new Float32Array(Math.round(sampleRate / 10))
    this.at = 0
  }
  process(inputs) {
    const input = inputs[0][0]
    if (!input) return true
    for (let i = 0; i < input.length; i++) {
      this.block[this.at++] = input[i]
      if (this.at === this.block.length) {
        this.port.postMessage(this.block)
        this.at = 0
      }
    }
    return true
  }
}
registerProcessor('mic', Mic)
