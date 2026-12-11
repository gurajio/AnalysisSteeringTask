'use strict';

// 動画トラック1本のMP4／QuickTimeに、試行ごとの正確なフレーム時間を記録する。
function assembleMovie(samples, config, width, height) {
  const ascii = text => new TextEncoder().encode(text);
  function words(values, size = 4) {
    const out = new Uint8Array(values.length * size);
    const view = new DataView(out.buffer);
    values.forEach((v, i) => size === 4 ? view.setUint32(i * size, v) : view.setUint16(i * size, v));
    return out;
  }
  function join(parts) {
    const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
    let offset = 0;
    for (const p of parts) { out.set(p, offset); offset += p.length; }
    return out;
  }
  function box(type, ...parts) {
    const size = 8 + parts.reduce((n, p) => n + p.length, 0);
    return join([words([size]), ascii(type), ...parts]);
  }
  const zero = n => new Uint8Array(n);
  const full = (type, flags, ...parts) => box(type, words([flags]), ...parts);
  const matrix = words([65536, 0, 0, 0, 65536, 0, 0, 0, 0x40000000]);
  const sizes = samples.map(s => s.data.byteLength ?? s.data.size);
  const mediaSize = sizes.reduce((a, b) => a + b, 0);
  const duration = samples.reduce((n, s) => n + s.ticks, 0);
  if (duration > 0xffffffff) throw RangeError('動画が長すぎるため、この形式に収まりません');
  const ftyp = config ? box('ftyp', ascii('isom'), words([512]), ascii('isomiso2avc1mp41'))
                      : box('ftyp', ascii('qt  '), words([0]), ascii('qt  '));
  const timeRuns = [], keys = [];
  samples.forEach((s, i) => {
    if (timeRuns.length && timeRuns[timeRuns.length - 1] === s.ticks) timeRuns[timeRuns.length - 2]++;
    else timeRuns.push(1, s.ticks);
    if (s.key) keys.push(i + 1);
  });
  const sampleEntry = box(config ? 'avc1' : 'jpeg', zero(6), words([1], 2), zero(16), words([width, height], 2),
    words([72 * 65536, 72 * 65536, 0]), words([1], 2), zero(32), words([24, 65535], 2),
    config ? box('avcC', config) : zero(0));
  const tables = box('stbl', full('stsd', 0, words([1]), sampleEntry),
    full('stts', 0, words([timeRuns.length / 2]), words(timeRuns)),
    full('stsc', 0, words([1, 1, samples.length, 1])),
    full('stsz', 0, words([0, samples.length]), words(sizes)),
    full('stco', 0, words([1, ftyp.length + 8])), full('stss', 0, words([keys.length]), words(keys)));
  const info = box('minf', full('vmhd', 1, zero(8)), box('dinf', full('dref', 0, words([1]), full('url ', 1))), tables);
  const media = box('mdia', full('mdhd', 0, words([0, 0, 90000, duration]), words([0x55c4, 0], 2)),
    full('hdlr', 0, words([0]), ascii('vide'), zero(12), ascii('Video\0')), info);
  const track = box('trak', full('tkhd', 7, words([0, 0, 1, 0, duration]), zero(16), matrix,
    words([width * 65536, height * 65536])), media);
  const movie = box('moov', full('mvhd', 0, words([0, 0, 90000, duration, 65536]), words([256], 2),
    zero(10), matrix, zero(24), words([2])), track);
  return new Blob([ftyp, words([mediaSize + 8]), ascii('mdat'), ...samples.map(s => s.data), movie],
    {type: config ? 'video/mp4' : 'video/quicktime'});
}

async function encodeReplay(canvas, trials, paintFrame, job, progress) {
  const settings = {codec: 'avc1.42001f', width: canvas.width, height: canvas.height, framerate: 30,
    bitrate: 3200000, latencyMode: 'quality', avc: {format: 'avc'}};
  let supported = false;
  if (typeof VideoEncoder !== 'undefined' && typeof VideoFrame !== 'undefined') {
    try { supported = (await VideoEncoder.isConfigSupported(settings)).supported; } catch {}
  }
  if (supported) {
    try { return await encodeFrames(canvas, trials, paintFrame, job, progress, settings); }
    catch (error) {
      if (job.cancelled || error instanceof RangeError) throw error;
    }
  }
  return encodeFrames(canvas, trials, paintFrame, job, progress, null);
}

async function encodeFrames(canvas, trials, paintFrame, job, progress, settings) {
  let encoder, config, error, written = 0, byteCount = 0;
  const samples = [];
  function receive(chunk, meta) {
    if (meta?.decoderConfig?.description) config = new Uint8Array(meta.decoderConfig.description).slice();
    const sample = samples[written++];
    if (!sample || sample.timestamp !== chunk.timestamp) {
      error = Error('動画フレームの時刻が一致しませんでした');
      return;
    }
    sample.data = new Uint8Array(chunk.byteLength);
    chunk.copyTo(sample.data);
    sample.key = chunk.type === 'key';
    byteCount += chunk.byteLength;
  }
  try {
    if (settings) {
      encoder = new VideoEncoder({output: receive, error: e => { error = e; }});
      encoder.configure(settings);
    }
    for (const [index, trial] of trials.entries()) {
      const start = Math.round(trial.start * 90), end = Math.round(trial.end * 90);
      for (let t = start; t < end; t += 3000) {
        if (job.cancelled) throw Error('書き出しを中止しました。');
        if (error) throw error;
        if (byteCount >= 256 * 1024 * 1024) throw RangeError('動画が保存上限の256 MiBを超えました');
        const ticks = Math.min(3000, end - t);
        const timestamp = Math.round(t * 1000 / 90);
        const sample = {timestamp, ticks};
        samples.push(sample);
        paintFrame(trial, index, (t - start) / 90);
        if (encoder) {
          const frame = new VideoFrame(canvas, {timestamp, duration: Math.round((t + ticks) * 1000 / 90) - timestamp});
          try { encoder.encode(frame, {keyFrame: (t - start) % 180000 === 0}); }
          finally { frame.close(); }
        } else {
          sample.data = await new Promise((ok, fail) => canvas.toBlob(
            blob => blob ? ok(blob) : fail(Error('動画フレームを生成できませんでした')), 'image/jpeg', .86));
          sample.key = true;
          byteCount += sample.data.size;
        }
        if (samples.length % 12 === 0) {
          if (encoder) await encoder.flush();
          progress(trial.start + (t - start) / 90, encoder ? 'MP4' : 'MOV');
          await new Promise(resolve => setTimeout(resolve, 0));
        }
      }
    }
    if (encoder) {
      await encoder.flush();
      if (error) throw error;
      if (written !== samples.length || !config?.length) throw Error('動画の全フレームを書き出せませんでした');
    }
    if (job.cancelled) throw Error('書き出しを中止しました。');
    return assembleMovie(samples, config, canvas.width, canvas.height);
  } finally {
    if (encoder && encoder.state !== 'closed') encoder.close();
  }
}
