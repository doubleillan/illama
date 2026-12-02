const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const script = fs.readFileSync(path.join(__dirname, 'web', 'inference-network.js'), 'utf8');

function footer(state, metrics, stats = null, model = 'illama/test') {
  const message = {role: 'assistant', generationState: state, generation_metrics: metrics};
  const page = {document: {getElementById: id => id === 'sendStopBtn'}, messages: [message],
    currentRuntimeStats: stats, isSending: state === 'running', getCurrentMeta: () => ({model})};
  page.window = page;
  vm.runInNewContext(script, page);
  return page.generationMetricsText(message);
}

test('live, stopped and finished footers use distinct counters', () => {
  const metrics = {prefill_tps: 20, generation_tps: 6, prompt_tokens: 100, output_tokens: 8};
  assert.match(footer('running', {}), /생성 중 집계 대기/);
  assert.match(footer('running', {...metrics, output_tokens: 0}), /생성 중 0토큰/);
  assert.match(footer('running', metrics), /프리필 20.0 tok\/s · 디코드 6.0 tok\/s · 생성 중 8토큰$/);
  assert.match(footer('cancelled', metrics), /생성 8토큰$/);
  assert.match(footer('completed', {...metrics, total_tokens: 108}), /생성 8토큰 · 입력 100토큰 · 총 108토큰$/);
  assert.match(footer('completed', {output_tokens: 7, total_tokens: null}), /생성 7토큰 · 입력 미측정 · 총 미측정$/);
});

test('an older cached local response uses matching final stats only', () => {
  const metrics = {prefill_seconds: 2, prompt_tokens: 20, output_tokens: 8};
  const stats = {prompt_tokens: 20, output_tokens: 8, cached_input_tokens: 80};
  assert.match(footer('completed', metrics, stats), /입력 100토큰 · 총 108토큰$/);
  assert.match(footer('completed', metrics, {...stats, output_tokens: 7}), /총 미측정$/);
  assert.match(footer('completed', metrics, stats, 'api/test'), /총 미측정$/);
  assert.doesNotMatch(footer('cancelled', metrics, stats), /총 /);
});
