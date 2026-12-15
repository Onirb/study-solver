import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const app = require('../web/app.js');

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');

test('web/app.js validates supported formats and builds clean auto payload', () => {
  assert.equal(app.detectInputFormat('lista.PDF'), 'pdf');
  assert.equal(app.detectInputFormat('foto.png'), 'image');
  assert.equal(app.detectInputFormat('arquivo.exe'), null);

  assert.equal(app.validateUploadFile('calculo.pdf', 1024).ok, true);
  assert.equal(app.validateUploadFile('bad.exe', 1024).ok, false);
  assert.equal(app.validateUploadFile('big.pdf', 25 * 1024 * 1024).ok, false);

  const payload = app.buildAutoProcessPayload({
    filename: 'questao.md',
    content_base64: 'YWJj',
    provider: 'auto',
    use_rag: true,
    instructions: 'Resolver só a questão 4',
  });
  assert.equal(payload.provider, 'auto');
  assert.equal(payload.output_format, 'pdf');
  assert.equal(payload.use_rag, true);
  assert.equal(payload.instructions, 'Resolver só a questão 4');
});

test('web/app.js formats provider health status pills accurately', () => {
  assert.equal(app.formatProviderStatus(null).tone, 'bad');
  assert.equal(app.formatProviderStatus({ status: 'ok', auto_chain: ['mock'] }).tone, 'warn');

  const ollamaStatus = app.formatProviderStatus({
    status: 'ok',
    auto_chain: ['ollama:phi4-mini:3.8b', 'mock'],
  });
  assert.equal(ollamaStatus.tone, 'ok');
  assert.match(ollamaStatus.text, /Ollama \(phi4-mini:3\.8b\)/);
});

test('web/index.html is minimal, standalone, and decoupled from computational-science-lab', () => {
  const html = fs.readFileSync(path.join(ROOT, 'web', 'index.html'), 'utf-8');
  assert.match(html, /id="solveBtn"/);
  assert.match(html, /id="settingsDrawer"/);
  assert.match(html, /id="focusInput"/);
  assert.doesNotMatch(html, /computational-science-lab/i);
  assert.doesNotMatch(html, /catalogo\.html/);
  assert.doesNotMatch(html, /fallbackChainInput/);
  assert.doesNotMatch(html, /useSchemaCheck/);
  assert.doesNotMatch(html, /apiUrl/);
});

test('web/app.js resolves API base for Live Preview fallback and web/styles.css honors [hidden]', () => {
  assert.deepEqual(
    app.getApiCandidateBases({ protocol: 'http:', origin: 'http://127.0.0.1:3002' }),
    ['http://127.0.0.1:3002', 'http://127.0.0.1:8787'],
  );
  assert.deepEqual(
    app.getApiCandidateBases({ protocol: 'http:', origin: 'http://127.0.0.1:8787' }),
    ['http://127.0.0.1:8787'],
  );
  assert.deepEqual(
    app.getApiCandidateBases({ protocol: 'file:', origin: 'null' }),
    ['http://127.0.0.1:8787'],
  );

  const css = fs.readFileSync(path.join(ROOT, 'web', 'styles.css'), 'utf-8');
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);
});

test('web/app.js formats symbolic answers for KaTeX and web/index.html loads KaTeX auto-render', () => {
  assert.equal(app.formatMathAnswerHtml('12*x^2 - 6*x + 2', null), '<strong>$12x^2 - 6x + 2$</strong>');
  assert.equal(app.formatMathAnswerHtml('2*x*sin(x) + x^2*cos(x)', null), '<strong>$2x \\sin(x) + x^2 \\cos(x)$</strong>');
  assert.equal(app.formatMathAnswerHtml(12, 'J'), '<strong>12 J</strong>');
  assert.equal(app.formatMathAnswerHtml('Revisar trecho manualmente', null), '<strong>Revisar trecho manualmente</strong>');

  const html = fs.readFileSync(path.join(ROOT, 'web', 'index.html'), 'utf-8');
  assert.match(html, /katex\.min\.css/);
  assert.match(html, /auto-render\.min\.js/);
});
