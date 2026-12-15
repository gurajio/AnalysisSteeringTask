'use strict';

const byId = id => document.getElementById(id);
const screenCanvas = byId('screen');
const ctx = screenCanvas.getContext('2d');
const seconds = ms => (ms / 1000).toFixed(2);
const outcome = row => row.success ? '成功' : '失敗';
const trialLabel = row => `試行 ${row.trial} / attempt ${row.attempt}`;
const chapterLabel = i => i === 0 ? '起点' : `+${i}`;
const anchorColor = 'rgba(205, 45, 57, 0.53)';
const followingColor = 'rgba(84, 84, 84, 0.55)';
const previewParams = new URLSearchParams(location.hash.slice(1));
const preview = previewParams.has('preview');
let revision, origin, trials = [], total = 0, position = 0, active = -1;
let generation = 0, animation = 0, recording = null, fileUrl = null, orderNote = '';

async function api(path, data) {
  const options = data === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)
  };
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw Error(result.error || 'データを取得できませんでした');
  return result;
}

function selection() {
  return {revision, participant: byId('participant').value, criterion: byId('criterion').value,
    anchor: Number(byId('anchor').value)};
}

function message(id, text, error = false) {
  const target = byId(id);
  target.textContent = text;
  target.classList.toggle('error', error);
}

function pause() {
  cancelAnimationFrame(animation);
  animation = 0;
  byId('play').textContent = '再生';
}

function clearFile() {
  if (fileUrl) URL.revokeObjectURL(fileUrl);
  fileUrl = null;
  byId('file').removeAttribute('href');
  byId('file').hidden = true;
}

function reset() {
  pause();
  clearFile();
  trials = [];
  total = position = 0;
  active = -1;
  byId('viewer').hidden = true;
  byId('chapters').replaceChildren();
  message('exportStatus', '');
  return ++generation;
}

async function loadCatalog() {
  const version = reset();
  const select = byId('anchor');
  select.replaceChildren();
  select.disabled = true;
  message('status', '起点を読み込み中…');
  try {
    const result = await api('/api/replay/catalog', selection());
    if (version !== generation) return;
    orderNote = result.note;
    for (const r of result.anchors) {
      const option = new Option(`${r.phase}・${r.condition}　${trialLabel(r)}　${outcome(r)}　後続 ${r.following}/5`, r.id);
      option.title = `${r.error}　${r.source}（${r.line}行）`;
      select.add(option);
    }
    if (!select.length) {
      message('status', 'この参加者には、選んだ定義に該当する起点がありません。');
      return;
    }
    select.disabled = false;
    await loadClip();
  } catch (error) {
    if (version === generation) message('status', error.message, true);
  }
}

async function loadClip() {
  const version = reset();
  message('status', '起点と後続の軌跡を読み込み中…');
  try {
    const clip = await api('/api/replay', selection());
    if (version !== generation) return;
    origin = clip.origin;
    trials = [origin, ...clip.trials];
    const count = byId('anchor').options.length;
    const following = clip.trials.length;
    const tail = following < 5 ? '（記録末尾）' : '';
    message('status', preview ? `起点　${trialLabel(origin)}　／　後続${following}試行${tail}` :
      `起点 ${byId('anchor').selectedIndex + 1}/${count}件　${outcome(origin)}（${origin.error || '理由なし'}）。起点1回＋後続${following}回${tail}。${orderNote}`);
    for (const [i, trial] of trials.entries()) {
      prepareTrails(trial, trials.slice(0, i));
      trial.start = total;
      total += trial.span || 1000;
      trial.end = total;
      const item = document.createElement(preview ? 'div' : 'button');
      item.className = 'trial';
      const title = document.createElement('strong');
      title.textContent = `${chapterLabel(i)}　${trialLabel(trial)}`;
      const detail = document.createElement('span');
      const mt = trial.mt === null ? '全MT不明' : `全MT ${trial.mt} ms`;
      detail.textContent = `${trial.phase}・${trial.condition}　${outcome(trial)}　${mt}`;
      item.append(title, detail);
      item.title = `${trial.source}（${trial.line}行）`;
      if (!preview) {
        item.type = 'button';
        item.onclick = () => { pause(); draw(trial.start); };
      }
      byId('chapters').append(item);
    }
    byId('seek').max = total;
    byId('viewer').hidden = false;
    draw(0);
    if (preview) play(Number(byId('speed').value));
  } catch (error) {
    if (version === generation) message('status', error.message, true);
  }
}

function label(text, x, y, size, color, align = 'left', weight = 500) {
  ctx.font = `${weight} ${size}px -apple-system, BlinkMacSystemFont, "Hiragino Sans", sans-serif`;
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.fillText(text, x, y);
}

function corridor(g) {
  ctx.save();
  ctx.transform(...g.direction, ...g.normal, ...g.start);
  const far = Math.hypot(...g.size) + g.amplitude;
  const half = Math.max(g.width, 8) / 2;
  function section(from, to, color, edge) {
    ctx.fillStyle = color;
    ctx.fillRect(from, -half, to - from, 2 * half);
    ctx.strokeStyle = edge;
    ctx.lineWidth = 1.8;
    ctx.strokeRect(from, -half, to - from, 2 * half);
  }
  section(-far, -100, '#def0e4', '#40876c');
  section(-100, g.amplitude + 100, '#f0f6ff', '#577da9');
  if (g.mode === 'pilot') {
    section(-100, 0, '#fff3c3', '#af9440');
    section(g.amplitude, g.amplitude + 100, '#fff3c3', '#af9440');
  }
  section(g.amplitude + 100, far, '#fff0d9', '#b47d43');
  ctx.beginPath();
  ctx.setLineDash([9, 11]);
  ctx.moveTo(-far, 0);
  ctx.lineTo(far, 0);
  ctx.strokeStyle = '#8da6a3';
  ctx.stroke();
  ctx.beginPath();
  ctx.strokeStyle = '#4b6874';
  ctx.lineWidth = 3;
  for (const along of [0, g.amplitude]) {
    ctx.moveTo(along, -half - 10);
    ctx.lineTo(along, half + 10);
  }
  ctx.stroke();
  ctx.restore();
}

function traceAt(points, ms) {
  if (!points.length || ms < points[0][0]) return null;
  const path = new Path2D();
  let [, x, y] = points[0];
  let moved = false;
  path.moveTo(x, y);
  for (let i = 1; i < points.length; i++) {
    let [t, nx, ny] = points[i];
    if (ms < t) {
      const prev = points[i - 1][0];
      const u = (ms - prev) / (t - prev);
      nx = x + (nx - x) * u;
      ny = y + (ny - y) * u;
    }
    moved ||= nx !== x || ny !== y;
    x = nx;
    y = ny;
    path.lineTo(x, y);
    if (ms <= t) break;
  }
  return {path, x, y, moved};
}

function prepareTrails(trial, earlier) {
  trial.fullTrace = traceAt(trial.points, Infinity);
  trial.history = [];
  const different = [], missing = [];
  const g = trial.geometry;
  for (const [i, past] of earlier.entries()) {
    const p = past.geometry;
    if (!past.fullTrace || !p) missing.push(chapterLabel(i));
    else if (g && p.amplitude === g.amplitude && p.width === g.width && p.mode === g.mode) trial.history.push(past);
    else if (g) different.push(chapterLabel(i));
  }
  const notes = [];
  if (different.length) notes.push(`通路・モードが異なるため重ね描き対象外　${different.join('、')}`);
  if (missing.length) notes.push(`軌跡・寸法の記録不足　${missing.join('、')}`);
  trial.historyNote = notes.join('　／　');
}

function strokeTrace(trace, isAnchor, scale) {
  const color = isAnchor ? anchorColor : followingColor;
  const width = (isAnchor ? 4.4 : 2.1) / scale;
  if (!trace.moved) {
    ctx.beginPath();
    ctx.arc(trace.x, trace.y, width / 2, 0, 2 * Math.PI);
    ctx.fillStyle = color;
    ctx.fill();
    return;
  }
  ctx.lineWidth = width;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  ctx.strokeStyle = color;
  ctx.stroke(trace.path);
}

function cursor(trace, scale, outside) {
  ctx.beginPath();
  ctx.arc(trace.x, trace.y, 7 / scale, 0, 2 * Math.PI);
  ctx.fillStyle = outside ? '#c34c16' : '#08766e';
  ctx.fill();
  ctx.strokeStyle = 'white';
  ctx.lineWidth = 2 / scale;
  ctx.stroke();
}

function paint(trial, i, ms) {
  const w = screenCanvas.width, h = screenCanvas.height;
  const top = 73, bottom = h - 44;
  const g = trial.geometry;
  const outside = trial.events.some(([a, b]) => a <= ms && ms <= b);
  ctx.fillStyle = '#e4ebe8';
  ctx.fillRect(0, 0, w, h);
  if (g) {
    const scale = Math.min(w / g.size[0], (bottom - top) / g.size[1]);
    const dx = (w - g.size[0] * scale) / 2;
    const dy = top + (bottom - top - g.size[1] * scale) / 2;
    ctx.save();
    ctx.translate(dx, dy);
    ctx.scale(scale, scale);
    ctx.beginPath();
    ctx.rect(0, 0, ...g.size);
    ctx.clip();
    corridor(g);
    for (const past of trial.history) strokeTrace(past.fullTrace, past === origin, scale);
    const last = trial.points.at(-1)?.[0];
    const trace = ms >= last ? trial.fullTrace : traceAt(trial.points, ms);
    if (trace) {
      strokeTrace(trace, i === 0, scale);
      if (ms <= last) cursor(trace, scale, outside);
    }
    ctx.restore();
  }
  const points = trial.points;
  let note = '';
  if (!trial.span) note = '操作時間の記録なし（説明を1秒表示）';
  else if (!points.length) note = '軌跡の記録なし';
  else if (!g) note = '通路寸法が不明';
  else if (ms < points[0][0] || ms > points[points.length - 1][0]) note = 'この時刻の位置は未記録';
  else if (outside) note = '逸脱イベント中';
  ctx.fillStyle = anchorColor;
  ctx.fillRect(26, top + 21, 32, 4.4);
  label('起点の軌跡', 66, top + 29, 18, '#3f5b59');
  ctx.fillStyle = followingColor;
  ctx.fillRect(183, top + 22, 32, 2.1);
  label('後続の軌跡', 223, top + 29, 18, '#3f5b59');
  if (note) label(note, 26, top + 59, 21, outside ? '#98411a' : '#3f5b59');
  if (trial.historyNote) label(trial.historyNote, 26, top + (note ? 86 : 56), 17, '#3f5b59');
  ctx.fillStyle = '#173c3e';
  ctx.fillRect(0, 0, w, top);
  const chapter = i === 0 ? '起点' : `${chapterLabel(i)}/${trials.length - 1}`;
  label(`${chapter}　${trialLabel(trial)}　${outcome(trial)}`, 24, 47, 27, 'white', 'left', 600);
  label(`参加者 ${byId('participant').value}　${trial.phase} / ${trial.condition}`, w - 24, 46, 23, '#deefea', 'right');
  ctx.fillStyle = '#f6f9f7';
  ctx.fillRect(0, bottom, w, h - bottom);
  const criterion = byId('criterion').value === 'failure' ? '実験上の失敗' : '逸脱イベントあり';
  label(`起点　${trialLabel(origin)}（${criterion}）`, 24, h - 14, 18, '#45645e');
  const current = trial.span ? `${Math.round(ms)} ms` : '不明';
  label(`試行内 ${current}　／　全MT ${trial.mt === null ? '不明' : trial.mt + ' ms'}`, w - 24, h - 14, 20, '#193e3c', 'right');
}

function draw(ms) {
  position = Math.max(0, Math.min(ms, total));
  let i = trials.findIndex(r => r.end > position);
  if (i < 0) i = trials.length - 1;
  const trial = trials[i];
  paint(trial, i, position - trial.start);
  byId('seek').value = position;
  byId('clock').textContent = `${seconds(position)} / ${seconds(total)} 秒`;
  if (i === active) return;
  active = i;
  [...byId('chapters').children].forEach((button, j) => button.setAttribute('aria-current', String(j === i)));
  message('source', `${trial.source}（${trial.line}行）　${trial.error || '理由なし'}　countedAsTrial=${trial.counted}`);
}

function play(rate) {
  pause();
  if (position >= total) draw(0);
  const initial = position, start = performance.now();
  byId('play').textContent = '一時停止';
  function step() {
    draw(initial + (performance.now() - start) * rate);
    if (position < total) animation = requestAnimationFrame(step);
    else pause();
  }
  animation = requestAnimationFrame(step);
}

function lockExport(locked) {
  for (const id of ['participant', 'criterion', 'anchor', 'speed', 'play', 'seek', 'save']) byId(id).disabled = locked;
  for (const button of byId('chapters').children) button.disabled = locked;
  byId('cancel').hidden = !locked;
  byId('cancel').disabled = false;
}

async function exportVideo() {
  if (recording || !trials.length) return;
  pause();
  clearFile();
  const restore = position, selected = selection();
  const job = {cancelled: false};
  recording = job;
  lockExport(true);
  message('exportStatus', '記録時刻に合わせて動画を書き出し中…');
  try {
    const blob = await encodeReplay(screenCanvas, trials, paint, job, (ms, format) => {
      draw(ms);
      message('exportStatus', `${format}を書き出し中　${Math.round(ms / total * 100)}%`);
    });
    byId('cancel').disabled = true;
    message('exportStatus', '動画を保存中…');
    const response = await fetch('/api/replay/save?' + new URLSearchParams(selected), {
      method: 'POST', headers: {'Content-Type': blob.type}, body: blob
    });
    const result = await response.json();
    if (!response.ok) throw Error(result.error || '動画を保存できませんでした');
    fileUrl = URL.createObjectURL(blob);
    byId('file').href = fileUrl;
    byId('file').hidden = false;
    message('exportStatus', `保存しました　${result.path}`);
  } catch (error) {
    message('exportStatus', error.message, !job.cancelled);
  } finally {
    recording = null;
    lockExport(false);
    draw(restore);
  }
}

byId('participant').onchange = byId('criterion').onchange = loadCatalog;
byId('anchor').onchange = loadClip;
byId('play').onclick = () => animation ? pause() : play(Number(byId('speed').value));
byId('speed').onchange = () => { if (animation) play(Number(byId('speed').value)); };
byId('seek').oninput = () => { pause(); draw(Number(byId('seek').value)); };
byId('save').onclick = exportVideo;
byId('cancel').onclick = () => { if (recording) recording.cancelled = true; };
if (preview) {
  document.body.classList.add('preview');
  const participant = previewParams.get('participant');
  revision = previewParams.get('revision');
  byId('participant').add(new Option(participant, participant));
  byId('criterion').value = 'deviation';
  const anchor = previewParams.get('anchor');
  byId('anchor').add(new Option(anchor, anchor));
  document.querySelector('aside h2').textContent = '再生順';
  loadClip();
} else api('/api/meta').then(meta => {
  revision = meta.revision;
  if (!meta.participants.length) return message('status', 'inputCSVに参加者の記録がありません。');
  for (const p of meta.participants) byId('participant').add(new Option(p, p));
  byId('participant').disabled = byId('criterion').disabled = false;
  return loadCatalog();
}).catch(error => message('status', error.message, true));
