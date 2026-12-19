/**
 * Pure TypeScript media preprocessing matching `system_one/media.py`:
 *   - SigLIP image normalization (`[3, 224, 224]` float32 in `[-1, 1]`)
 *   - Whisper 80-bin Slaney log-mel spectrogram (`[80, 3000]` + `[1500]` float32 frame mask)
 *   - PCM WAV decoder (browser & Node safe, zero dependencies)
 */

export const IMAGE_SIZE = 224;
export const WHISPER_SAMPLE_RATE = 16000;
export const WHISPER_N_FFT = 400;
export const WHISPER_HOP_LENGTH = 160;
export const WHISPER_N_MELS = 80;
export const WHISPER_N_FRAMES = 3000;
export const WHISPER_ENCODER_FRAMES = 1500;
export const WHISPER_CHUNK_SAMPLES = WHISPER_N_FRAMES * WHISPER_HOP_LENGTH;

let cachedMelFilters: Float32Array | null = null;
let cachedHann: Float32Array | null = null;
let cachedCos: Float32Array | null = null;
let cachedSin: Float32Array | null = null;

/** Resize RGBA pixel buffer with bilinear sampling and normalize for SigLIP `[3, 224, 224]`. */
export function rgbToSiglipTensor(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  size = IMAGE_SIZE,
): Float32Array {
  const out = new Float32Array(3 * size * size);
  const plane = size * size;
  const xScale = width / size;
  const yScale = height / size;
  for (let y = 0; y < size; y++) {
    const sy = Math.min(height - 1, Math.floor((y + 0.5) * yScale));
    for (let x = 0; x < size; x++) {
      const sx = Math.min(width - 1, Math.floor((x + 0.5) * xScale));
      const p = (sy * width + sx) * 4;
      const idx = y * size + x;
      out[idx] = (rgba[p] / 255.0 - 0.5) / 0.5;
      out[plane + idx] = (rgba[p + 1] / 255.0 - 0.5) / 0.5;
      out[2 * plane + idx] = (rgba[p + 2] / 255.0 - 0.5) / 0.5;
    }
  }
  return out;
}

function hzToMelSlaney(f: number): number {
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / (200.0 / 3.0);
  const logstep = Math.log(6.4) / 27.0;
  return f < minLogHz ? f / (200.0 / 3.0) : minLogMel + Math.log(Math.max(f, 1e-12) / minLogHz) / logstep;
}

function melToHzSlaney(m: number): number {
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / (200.0 / 3.0);
  const logstep = Math.log(6.4) / 27.0;
  return m < minLogMel ? (200.0 / 3.0) * m : minLogHz * Math.exp(logstep * (m - minLogMel));
}

function getMelFilters(): Float32Array {
  if (cachedMelFilters) return cachedMelFilters;
  const nFreqs = WHISPER_N_FFT / 2 + 1; // 201
  const melMin = hzToMelSlaney(0.0);
  const melMax = hzToMelSlaney(WHISPER_SAMPLE_RATE / 2.0);
  const hzPts = new Float64Array(WHISPER_N_MELS + 2);
  for (let i = 0; i < WHISPER_N_MELS + 2; i++) {
    const mel = melMin + ((melMax - melMin) * i) / (WHISPER_N_MELS + 1);
    hzPts[i] = melToHzSlaney(mel);
  }
  const filters = new Float32Array(WHISPER_N_MELS * nFreqs);
  for (let m = 0; m < WHISPER_N_MELS; m++) {
    const left = hzPts[m];
    const center = hzPts[m + 1];
    const right = hzPts[m + 2];
    const d1 = Math.max(center - left, 1e-12);
    const d2 = Math.max(right - center, 1e-12);
    const enorm = 2.0 / Math.max(right - left, 1e-12);
    for (let k = 0; k < nFreqs; k++) {
      const f = ((WHISPER_SAMPLE_RATE / 2.0) * k) / (nFreqs - 1);
      const val = Math.max(0.0, Math.min((f - left) / d1, (right - f) / d2));
      filters[m * nFreqs + k] = val * enorm;
    }
  }
  cachedMelFilters = filters;
  return filters;
}

function ensureDftTables() {
  if (cachedHann && cachedCos && cachedSin) return;
  const n = WHISPER_N_FFT;
  const nFreqs = n / 2 + 1;
  cachedHann = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    cachedHann[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / n));
  }
  cachedCos = new Float32Array(nFreqs * n);
  cachedSin = new Float32Array(nFreqs * n);
  for (let k = 0; k < nFreqs; k++) {
    const freq = (-2.0 * Math.PI * k) / n;
    const base = k * n;
    for (let t = 0; t < n; t++) {
      cachedCos[base + t] = Math.cos(freq * t);
      cachedSin[base + t] = Math.sin(freq * t);
    }
  }
}

export function resampleLinear(wav: Float32Array, origSr: number, targetSr = WHISPER_SAMPLE_RATE): Float32Array {
  if (origSr === targetSr || wav.length === 0) return wav;
  const newLen = Math.max(1, Math.round((wav.length * targetSr) / origSr));
  const out = new Float32Array(newLen);
  const ratio = wav.length / newLen;
  for (let i = 0; i < newLen; i++) {
    const pos = i * ratio;
    const lo = Math.floor(pos);
    const hi = Math.min(wav.length - 1, lo + 1);
    const frac = pos - lo;
    out[i] = wav[lo] * (1 - frac) + wav[hi] * frac;
  }
  return out;
}

/** Compute exact Whisper 80-bin Slaney log-mel `[80, 3000]` + valid encoder frame mask `[1500]`. */
export function whisperLogMel(
  waveform: Float32Array,
  sampleRate = WHISPER_SAMPLE_RATE,
): { mel: Float32Array; frameMask: Float32Array } {
  ensureDftTables();
  const hann = cachedHann!;
  const cosT = cachedCos!;
  const sinT = cachedSin!;
  const filters = getMelFilters();

  let wav = sampleRate === WHISPER_SAMPLE_RATE ? waveform : resampleLinear(waveform, sampleRate, WHISPER_SAMPLE_RATE);
  const origSamples = Math.min(wav.length, WHISPER_CHUNK_SAMPLES);
  const validMelFrames = Math.max(1, Math.ceil(origSamples / WHISPER_HOP_LENGTH));
  const validEncFrames = Math.max(1, Math.min(WHISPER_ENCODER_FRAMES, Math.ceil(validMelFrames / 2)));

  // Pad/trim to 30 s with reflect pad of 200 on each side
  const pad = WHISPER_N_FFT / 2;
  const padded = new Float32Array(WHISPER_CHUNK_SAMPLES + 2 * pad);
  const copyLen = Math.min(wav.length, WHISPER_CHUNK_SAMPLES);
  for (let i = 0; i < copyLen; i++) padded[pad + i] = Number.isFinite(wav[i]) ? wav[i] : 0;
  for (let i = 0; i < pad; i++) {
    padded[pad - 1 - i] = padded[pad + 1 + i];
    padded[pad + WHISPER_CHUNK_SAMPLES + i] = padded[pad + WHISPER_CHUNK_SAMPLES - 2 - i];
  }

  const nFreqs = WHISPER_N_FFT / 2 + 1;
  const melOut = new Float32Array(WHISPER_N_MELS * WHISPER_N_FRAMES);
  const frameBuf = new Float32Array(WHISPER_N_FFT);
  const magBuf = new Float32Array(nFreqs);

  // Only compute DFT on frames covering real audio (silence tail produces constant floor)
  const activeFrames = Math.min(WHISPER_N_FRAMES, validMelFrames + 4);
  let maxLog = -Infinity;

  for (let f = 0; f < WHISPER_N_FRAMES; f++) {
    if (f < activeFrames) {
      const start = f * WHISPER_HOP_LENGTH;
      for (let t = 0; t < WHISPER_N_FFT; t++) frameBuf[t] = padded[start + t] * hann[t];
      for (let k = 0; k < nFreqs; k++) {
        let re = 0;
        let im = 0;
        const base = k * WHISPER_N_FFT;
        for (let t = 0; t < WHISPER_N_FFT; t++) {
          const x = frameBuf[t];
          re += x * cosT[base + t];
          im += x * sinT[base + t];
        }
        magBuf[k] = re * re + im * im;
      }
      for (let m = 0; m < WHISPER_N_MELS; m++) {
        let s = 0;
        const fBase = m * nFreqs;
        for (let k = 0; k < nFreqs; k++) s += filters[fBase + k] * magBuf[k];
        const lv = Math.log10(Math.max(s, 1e-10));
        melOut[m * WHISPER_N_FRAMES + f] = lv;
        if (lv > maxLog) maxLog = lv;
      }
    } else {
      for (let m = 0; m < WHISPER_N_MELS; m++) {
        melOut[m * WHISPER_N_FRAMES + f] = -10.0;
      }
    }
  }

  const floorVal = maxLog - 8.0;
  for (let i = 0; i < melOut.length; i++) {
    const clamped = melOut[i] < floorVal ? floorVal : melOut[i];
    melOut[i] = (clamped + 4.0) / 4.0;
  }

  const frameMask = new Float32Array(WHISPER_ENCODER_FRAMES);
  for (let i = 0; i < validEncFrames; i++) frameMask[i] = 1.0;
  return { mel: melOut, frameMask };
}

/** Decode PCM 8/16/24/32-bit WAV bytes to mono Float32Array + sample rate. */
export function decodeWav(bytes: Uint8Array): { waveform: Float32Array; sampleRate: number } {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let channels = 1;
  let sampleRate = WHISPER_SAMPLE_RATE;
  let bitsPerSample = 16;
  let dataOffset = -1;
  let dataSize = 0;

  let pos = 12;
  while (pos + 8 <= bytes.byteLength) {
    const id = String.fromCharCode(bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]);
    const size = view.getUint32(pos + 4, true);
    if (id === "fmt ") {
      channels = view.getUint16(pos + 10, true);
      sampleRate = view.getUint32(pos + 12, true);
      bitsPerSample = view.getUint16(pos + 22, true);
    } else if (id === "data") {
      dataOffset = pos + 8;
      dataSize = Math.min(size, bytes.byteLength - dataOffset);
      break;
    }
    pos += 8 + size + (size % 2);
  }
  if (dataOffset < 0) throw new Error("Invalid WAV: missing data chunk");

  const bytesPerSample = bitsPerSample / 8;
  const frameCount = Math.floor(dataSize / (bytesPerSample * channels));
  const out = new Float32Array(frameCount);
  for (let i = 0; i < frameCount; i++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) {
      const off = dataOffset + (i * channels + c) * bytesPerSample;
      if (bitsPerSample === 16) sum += view.getInt16(off, true) / 32768.0;
      else if (bitsPerSample === 8) sum += (view.getUint8(off) - 128.0) / 128.0;
      else if (bitsPerSample === 32) sum += view.getInt32(off, true) / 2147483648.0;
      else if (bitsPerSample === 24) {
        let v = bytes[off] | (bytes[off + 1] << 8) | (bytes[off + 2] << 16);
        if (v & 0x800000) v -= 0x1000000;
        sum += v / 8388608.0;
      }
    }
    out[i] = sum / channels;
  }
  return { waveform: out, sampleRate };
}
