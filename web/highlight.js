export function highlight(song, length) {
  const {duration, level, perSecond, sections, beat, phase} = song;
  if (length >= duration) return {from: 0, to: duration};
  const mean = (from, to) => { let sum = 0, count = 0; for (let f = Math.max(0, Math.floor(from * perSecond)); f < Math.min(level.length, to * perSecond); f += 5) { sum += level[f]; count++; } return sum / (count || 1); };
  let best = -1, start = 0;
  for (const time of sections) {
    if (time + length > duration - 1) continue;
    const score = mean(time, time + length) + 0.6 * Math.max(0, mean(time, time + 6) - mean(time - 6, time));
    if (score > best) { best = score; start = time; }
  }
  const from = start ? Math.max(0, phase + Math.round((start - phase) / beat) * beat - 0.12) : 0;
  return {from, to: from + length};
}
