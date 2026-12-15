(function (root) {
  'use strict';

  const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
  const DEFAULT_LOCAL_API = 'http://127.0.0.1:8787';
  const EXT_MAP = {
    '.pdf': 'pdf',
    '.docx': 'docx',
    '.md': 'md',
    '.markdown': 'md',
    '.txt': 'txt',
    '.tex': 'tex',
    '.png': 'image',
    '.jpg': 'image',
    '.jpeg': 'image',
    '.webp': 'image',
  };

  function detectInputFormat(filename) {
    if (typeof filename !== 'string') return null;
    const clean = filename.trim().toLowerCase();
    const dot = clean.lastIndexOf('.');
    if (dot < 0) return null;
    return EXT_MAP[clean.slice(dot)] || null;
  }

  function validateUploadFile(filename, byteSize, maxBytes = MAX_UPLOAD_BYTES) {
    const clean = typeof filename === 'string' ? filename.trim() : '';
    if (!clean) {
      return { ok: false, format: null, error: 'Selecione um arquivo ou digite uma questão.' };
    }
    const format = detectInputFormat(clean);
    if (!format) {
      return {
        ok: false,
        format: null,
        error: 'Formato não suportado. Use PDF, imagem, DOCX, MD, TXT ou TEX.',
      };
    }
    if (typeof byteSize !== 'number' || !Number.isFinite(byteSize) || byteSize <= 0) {
      return { ok: false, format, error: 'Arquivo vazio ou tamanho inválido.' };
    }
    if (byteSize > maxBytes) {
      return {
        ok: false,
        format,
        error: `Arquivo excede o limite de ${(maxBytes / (1024 * 1024)).toFixed(1)} MB.`,
      };
    }
    return { ok: true, format, error: null };
  }

  function getApiCandidateBases(locationLike) {
    const loc = locationLike || (typeof window !== 'undefined' ? window.location : null);
    const proto = loc && typeof loc.protocol === 'string' ? loc.protocol.toLowerCase() : '';
    const origin = loc && typeof loc.origin === 'string' ? loc.origin.replace(/\/+$/, '') : '';
    if ((proto === 'http:' || proto === 'https:') && origin && origin !== 'null') {
      return origin === DEFAULT_LOCAL_API ? [DEFAULT_LOCAL_API] : [origin, DEFAULT_LOCAL_API];
    }
    return [DEFAULT_LOCAL_API];
  }

  function encodeTextBase64(text) {
    if (typeof Buffer !== 'undefined') {
      return Buffer.from(String(text), 'utf-8').toString('base64');
    }
    const bytes = new TextEncoder().encode(String(text));
    return arrayBufferToBase64(bytes.buffer);
  }

  function arrayBufferToBase64(buffer) {
    const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
    if (typeof Buffer !== 'undefined') {
      return Buffer.from(bytes).toString('base64');
    }
    let binary = '';
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
    }
    return btoa(binary);
  }

  function base64ToUint8Array(b64) {
    if (typeof Buffer !== 'undefined') {
      return new Uint8Array(Buffer.from(String(b64), 'base64'));
    }
    const bin = atob(String(b64));
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      out[i] = bin.charCodeAt(i);
    }
    return out;
  }

  function buildAutoProcessPayload(opts) {
    const o = opts || {};
    const filename = String(o.filename || 'questao.md').trim() || 'questao.md';
    const format = o.input_format || detectInputFormat(filename) || 'md';
    const payload = {
      filename,
      content_base64: String(o.content_base64 || ''),
      input_format: format,
      task_type: o.task_type || 'physics_math_solver',
      provider: o.provider || 'auto',
      output_format: o.output_format || 'pdf',
      instructional_mode: true,
    };
    if (typeof o.use_rag === 'boolean') {
      payload.use_rag = o.use_rag;
    }
    if (o.instructions && String(o.instructions).trim()) {
      payload.instructions = String(o.instructions).trim();
    }
    return payload;
  }

  function summarizeCostSnapshot(snapshot) {
    const snap = snapshot && typeof snapshot === 'object' ? snapshot : {};
    const totals = snap.totals || {};
    const models = Array.isArray(snap.by_model) ? snap.by_model : [];
    return {
      totalCalls: Number(totals.total_calls || 0),
      okCalls: Number(totals.ok_calls || 0),
      errorCalls: Number(totals.error_calls || 0),
      billedCostUsd: Number(totals.billed_cost_usd || 0),
      models,
    };
  }

  function formatProviderStatus(health) {
    if (!health || health.status !== 'ok') {
      return { text: 'API offline', tone: 'bad' };
    }
    const chain = Array.isArray(health.auto_chain) ? health.auto_chain : [];
    const primaryReal = chain.find((entry) => entry && entry !== 'mock');
    if (!primaryReal) {
      return { text: 'Pronto · Modo local (Mock)', tone: 'warn' };
    }
    if (primaryReal.startsWith('ollama:')) {
      return { text: `Pronto · Ollama (${primaryReal.slice(7)})`, tone: 'ok' };
    }
    if (primaryReal.startsWith('gemini:')) {
      return { text: 'Pronto · Gemini + Auto', tone: 'ok' };
    }
    return { text: `Pronto · ${primaryReal}`, tone: 'ok' };
  }

  function escapeHtml(val) {
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  const SYMBOLIC_CHARS_RE = /^[0-9a-zA-Z_+\-*/^().,\s\\{}]+$/;
  const SYMBOLIC_OP_OR_FN_RE = /(?:\^|\*|\/|\\|\b(?:sin|cos|tan|ln|log|sqrt|exp)\()/;
  const MATH_WORD_ALLOW = new Set(['sin', 'cos', 'tan', 'sec', 'csc', 'cot', 'ln', 'log', 'sqrt', 'exp', 'pi', 'e']);
  const AST_WRAPPERS = ['partial(', 'partial_sym(', 'diff(', 'diff_sym(', 'quad('];

  function isAstWrapper(expr) {
    const s = String(expr || '').trim().toLowerCase();
    return AST_WRAPPERS.some((p) => s.startsWith(p));
  }

  function looksLikeSymbolicMath(text) {
    const cleaned = String(text ?? '').trim();
    if (!cleaned || !SYMBOLIC_CHARS_RE.test(cleaned)) return false;
    if (!SYMBOLIC_OP_OR_FN_RE.test(cleaned)) return false;
    const words = cleaned.match(/[a-zA-Z]+/g) || [];
    for (const w of words) {
      if (w.length >= 4 && !MATH_WORD_ALLOW.has(w.toLowerCase())) return false;
    }
    return true;
  }

  function formatSymbolicMathLatex(expr) {
    let s = String(expr).trim().replace(/\*\*/g, '^');
    s = s.replace(/(^|[^\\])\b(sin|cos|tan|ln|log|exp)\(/g, '$1\\$2(');
    s = s.replace(/([0-9a-zA-Z)])\s*\*\s*(\\)/g, '$1 $2');
    s = s.replace(/(\d)\s*\*\s*([a-zA-Z(])/g, '$1$2');
    s = s.replace(/([a-zA-Z)])\s*\*\s*([a-zA-Z(])/g, '$1 $2');
    s = s.replace(/\s*\*\s*/g, ' \\cdot ');
    return s;
  }

  function formatMathAnswerHtml(answerValue, unit) {
    const unitHtml = unit ? ` ${escapeHtml(unit)}` : '';
    if (typeof answerValue === 'string' && looksLikeSymbolicMath(answerValue)) {
      return `<strong>$${escapeHtml(formatSymbolicMathLatex(answerValue))}$</strong>${unitHtml}`;
    }
    return `<strong>${escapeHtml(answerValue)}${unitHtml}</strong>`;
  }

  function renderMathInContainer(el) {
    if (!el || typeof window === 'undefined' || typeof window.renderMathInElement !== 'function') return;
    try {
      window.renderMathInElement(el, {
        delimiters: [
          { left: '$$', right: '$$', display: true },
          { left: '$', right: '$', display: false },
          { left: '\\[', right: '\\]', display: true },
          { left: '\\(', right: '\\)', display: false },
        ],
        throwOnError: false,
      });
    } catch (_err) {
      // Fallback silencioso para LaTeX cru se KaTeX estiver indisponível offline
    }
  }

  function triggerBlobDownload(bytes, filename, mimeType) {
    const blob = new Blob([bytes], { type: mimeType || 'application/octet-stream' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  function initBrowserUI() {
    if (typeof document === 'undefined') return;
    const $ = (id) => document.getElementById(id);

    const state = {
      fileName: '',
      fileBase64: '',
      fileByteSize: 0,
      textContent: '',
      kbAvailable: true,
      apiBase: '',
      apiConnected: false,
      lastCostSnapshot: null,
      inFlightController: null,
    };

    const PRESETS = {
      calc2: {
        filename: 'exemplo_calculo2.md',
        text: 'Para G(x,y) = x^2 y^3 - 2xy, calcule G_x(1,2) e G_y(1,2).',
      },
      physics: {
        filename: 'energia_cinetica.md',
        text: 'Calcule a energia cinética de um corpo com m = 4 kg e v = 5 m/s.',
      },
    };

    function showError(msg) {
      const box = $('errorBox');
      box.textContent = msg || '';
      box.hidden = !msg;
    }

    function updateFileChip() {
      const container = $('fileChipContainer');
      if (!state.fileName || !state.fileByteSize) {
        container.innerHTML = '';
        return;
      }
      const check = validateUploadFile(state.fileName, state.fileByteSize);
      const label = check.ok ? check.format.toUpperCase() : 'INVÁLIDO';
      container.innerHTML =
        `<span class="fileChip"><code>${escapeHtml(label)}</code> ` +
        `<strong>${escapeHtml(state.fileName)}</strong> ` +
        `(${Number(state.fileByteSize).toLocaleString('pt-BR')} bytes)` +
        `<button type="button" id="clearFileBtn" aria-label="Remover arquivo">×</button></span>`;
      const clearBtn = $('clearFileBtn');
      if (clearBtn) {
        clearBtn.addEventListener('click', () => {
          state.fileName = '';
          state.fileBase64 = '';
          state.fileByteSize = 0;
          $('fileInput').value = '';
          if (state.textContent) {
            setQuestionText(state.textContent, 'questao.md');
          } else {
            updateFileChip();
          }
        });
      }
    }

    function setQuestionText(text, filename) {
      state.textContent = text;
      $('textInput').value = text;
      if (text.trim()) {
        state.fileName = filename || 'questao.md';
        state.fileBase64 = encodeTextBase64(text);
        state.fileByteSize = text.length;
      } else if (!state.fileBase64) {
        state.fileName = '';
        state.fileByteSize = 0;
      }
      updateFileChip();
    }

    function applyHealth(health) {
      const pill = $('statusPill');
      const statusInfo = formatProviderStatus(health);
      pill.textContent = statusInfo.text;
      pill.className = `pill ${statusInfo.tone}`;

      const kbBadge = $('kbBadge');
      if (health && health.kb_exists) {
        state.kbAvailable = true;
        kbBadge.textContent = `RAG · ${Number(health.kb_entries || 0).toLocaleString('pt-BR')} fichas`;
        kbBadge.hidden = false;
      } else {
        state.kbAvailable = false;
        kbBadge.hidden = true;
      }

      const sel = $('providerSelect');
      const currentVal = sel.value || 'auto';
      const discovered = Array.isArray(health && health.available_providers) ? health.available_providers : [];
      sel.innerHTML = '<option value="auto">Automático (melhor disponível)</option>';
      for (const item of discovered) {
        if (!item || !item.id) continue;
        const opt = document.createElement('option');
        opt.value = item.id;
        opt.textContent = item.label || item.id;
        sel.appendChild(opt);
      }
      if (Array.from(sel.options).some((opt) => opt.value === currentVal)) {
        sel.value = currentVal;
      } else {
        sel.value = 'auto';
      }

      const autoChain = Array.isArray(health && health.auto_chain) ? health.auto_chain : [];
      $('autoChainHint').textContent = autoChain.length
        ? `Cadeia automática ativa: ${autoChain.join(' → ')}`
        : 'Conecte o servidor local para detectar modelos.';
    }

    async function refreshHealth() {
      const candidates = getApiCandidateBases();
      for (const base of candidates) {
        try {
          const resp = await fetch(`${base}/v1/health`);
          if (!resp.ok) continue;
          const ct = String(resp.headers.get('content-type') || '').toLowerCase();
          if (!ct.includes('application/json')) continue;
          const health = await resp.json();
          if (!health || health.service !== 'study-solver') continue;
          state.apiBase = base;
          state.apiConnected = true;
          applyHealth(health);
          return true;
        } catch (_err) {
          // Tenta o próximo endpoint candidato
        }
      }
      state.apiConnected = false;
      applyHealth(null);
      return false;
    }

    function renderCostTable(snapshot) {
      state.lastCostSnapshot = snapshot;
      const summary = summarizeCostSnapshot(snapshot);
      $('statCalls').textContent = String(summary.totalCalls);
      $('statOkErr').textContent = `${summary.okCalls} / ${summary.errorCalls}`;
      $('statBilled').textContent = `$${summary.billedCostUsd.toFixed(6)}`;

      const tbody = $('costModelBody');
      if (!summary.models.length) {
        tbody.innerHTML = '<tr><td colspan="4" style="color:var(--muted)">Sem chamadas registradas.</td></tr>';
        return;
      }
      tbody.innerHTML = summary.models
        .map(
          (m) =>
            `<tr>` +
            `<td><code>${escapeHtml(m.provider)}/${escapeHtml(m.model)}</code></td>` +
            `<td class="num">${m.ok_calls}/${m.error_calls}</td>` +
            `<td class="num">${m.rpm_last_60s}${m.quota_rpm != null ? `/${m.quota_rpm}` : ''}</td>` +
            `<td class="num">$${Number(m.billed_cost_usd || 0).toFixed(6)}</td>` +
            `</tr>`
        )
        .join('');
    }

    async function refreshCosts() {
      const base = state.apiBase || DEFAULT_LOCAL_API;
      try {
        const resp = await fetch(`${base}/v1/costs?limit=25&days=30`);
        if (!resp.ok) return;
        const ct = String(resp.headers.get('content-type') || '').toLowerCase();
        if (!ct.includes('application/json')) return;
        renderCostTable(await resp.json());
      } catch (_err) {
        // Ignorado silenciosamente se API indisponível
      }
    }

    function renderResults(res) {
      const section = $('resultsSection');
      const items = Array.isArray(res.solved_items) ? res.solved_items : [];
      const pp = res.postprocessing || {};
      const gen = res.generated_document || null;
      const verifiedCount = Number(pp.verified_count || 0);

      let html =
        `<div class="notebookHeader">` +
        `<div><strong>${escapeHtml(res.provider_used)}</strong> / <code>${escapeHtml(res.model_used)}</code> · ` +
        `<span>${items.length} ${items.length === 1 ? 'questão' : 'questões'}</span> · ` +
        `<span class="pill ${pp.needs_human_review ? 'warn' : 'ok'}">${verifiedCount} ${verifiedCount === 1 ? 'verificada' : 'verificadas'} AST</span>` +
        `</div><div class="downloadGroup">`;

      if (gen && gen.content_base64) {
        html += `<button type="button" id="downloadPdfBtn" class="btnPrimary">Baixar PDF</button>`;
      }
      if (gen && gen.latex_source) {
        html += `<button type="button" id="downloadTexBtn">Baixar .tex</button>`;
      }
      html += `</div></div>`;

      for (const item of items) {
        const st = item.verification_status || 'unverified';
        const pillClass = st === 'verified' ? 'ok' : st === 'mismatch' ? 'bad' : 'warn';
        const pillLabel = st === 'verified' ? 'Verificado' : st === 'mismatch' ? 'Divergente' : 'Revisar';
        const formulaHtml =
          item.formula_used && !isAstWrapper(item.formula_used)
            ? `<div class="formulaBlock">$$${escapeHtml(String(item.formula_used).replace(/\*\*/g, '^'))}$$</div>`
            : '';
        const stepsHtml =
          Array.isArray(item.steps) && item.steps.length
            ? `<ol>${item.steps.map((s) => `<li>${escapeHtml(s)}</li>`).join('')}</ol>`
            : '';

        html +=
          `<article class="solutionCard">` +
          `<div class="rowBetween"><h3>${escapeHtml(item.question_id)} · ${escapeHtml(item.topic)}</h3>` +
          `<span class="pill ${pillClass}">${pillLabel}</span></div>` +
          `<p class="solutionStatement">${escapeHtml(item.statement_summary)}</p>` +
          formulaHtml +
          `<div class="answerBanner">Resposta: ${formatMathAnswerHtml(item.answer_value, item.unit)}` +
          (item.computed_value !== null && item.computed_value !== undefined
            ? ` <span style="color:var(--muted);font-size:13px">(AST: ${escapeHtml(item.computed_value)})</span>`
            : '') +
          `</div>` +
          stepsHtml +
          (item.instructional_tip ? `<div class="tipNote">Dica: ${escapeHtml(item.instructional_tip)}</div>` : '') +
          (item.common_mistake_alert ? `<div class="alertNote">Atenção: ${escapeHtml(item.common_mistake_alert)}</div>` : '') +
          `</article>`;
      }

      section.innerHTML = html;
      section.hidden = false;
      renderMathInContainer(section);

      $('rawTexBox').textContent = gen && gen.latex_source ? gen.latex_source : '% Sem código .tex disponível.';
      $('rawJsonBox').textContent = JSON.stringify(res, null, 2);

      const dlPdfBtn = $('downloadPdfBtn');
      if (dlPdfBtn && gen && gen.content_base64) {
        dlPdfBtn.addEventListener('click', () => {
          triggerBlobDownload(base64ToUint8Array(gen.content_base64), gen.filename || 'resolucao.pdf', gen.mime_type);
        });
      }
      const dlTexBtn = $('downloadTexBtn');
      if (dlTexBtn && gen && gen.latex_source) {
        dlTexBtn.addEventListener('click', () => {
          const stem = String((res.document && res.document.filename) || 'resolucao').replace(/\.[^.]+$/, '') || 'resolucao';
          triggerBlobDownload(new TextEncoder().encode(gen.latex_source), `${stem}_resolucao.tex`, 'application/x-tex;charset=utf-8');
        });
      }
    }

    async function handleSolve() {
      showError('');
      if (state.inFlightController) return;

      const typedText = $('textInput').value.trim();
      if (typedText && !state.fileBase64) {
        setQuestionText($('textInput').value, 'questao.md');
      }
      const check = validateUploadFile(state.fileName, state.fileByteSize);
      if (!check.ok || !state.fileBase64) {
        showError(check.error || 'Selecione um arquivo ou digite uma questão.');
        return;
      }

      const payload = buildAutoProcessPayload({
        filename: state.fileName,
        content_base64: state.fileBase64,
        input_format: check.format,
        provider: $('providerSelect').value || 'auto',
        use_rag: state.kbAvailable,
        instructions: $('focusInput').value,
      });

      const solveBtn = $('solveBtn');
      const cancelBtn = $('cancelBtn');
      const controller = new AbortController();
      state.inFlightController = controller;
      solveBtn.disabled = true;
      solveBtn.textContent = 'Resolvendo...';
      cancelBtn.hidden = false;

      try {
        if (!state.apiConnected) {
          await refreshHealth();
        }
        const base = state.apiBase || DEFAULT_LOCAL_API;
        const resp = await fetch(`${base}/v1/process`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
          signal: controller.signal,
        });
        const ct = String(resp.headers.get('content-type') || '').toLowerCase();
        if (!ct.includes('application/json')) {
          throw new Error('Servidor da API não respondeu em JSON. Abra http://127.0.0.1:8787 ou verifique se cli.main serve está rodando.');
        }
        const body = await resp.json();
        if (!resp.ok) {
          throw new Error(body.message || body.error_code || `HTTP ${resp.status}`);
        }
        state.apiConnected = true;
        renderResults(body);
        await refreshCosts();
      } catch (err) {
        if (err && err.name === 'AbortError') {
          showError('Execução cancelada pelo usuário.');
        } else {
          showError(`Não foi possível processar agora: ${err.message}`);
        }
      } finally {
        state.inFlightController = null;
        solveBtn.disabled = false;
        solveBtn.textContent = 'Resolver';
        cancelBtn.hidden = true;
      }
    }

    function readSelectedFile(file) {
      if (!file) return;
      showError('');
      const check = validateUploadFile(file.name, file.size);
      state.fileName = file.name;
      state.fileByteSize = file.size;
      if (!check.ok) {
        state.fileBase64 = '';
        updateFileChip();
        showError(check.error);
        return;
      }
      const reader = new FileReader();
      reader.onload = () => {
        state.fileBase64 = arrayBufferToBase64(reader.result);
        if (check.format === 'md' || check.format === 'txt' || check.format === 'tex') {
          try {
            const decoded = new TextDecoder().decode(new Uint8Array(reader.result));
            state.textContent = decoded;
            $('textInput').value = decoded;
          } catch (_e) {
            // Keep textarea unchanged if decoding fails
          }
        }
        updateFileChip();
      };
      reader.readAsArrayBuffer(file);
    }

    $('fileInput').addEventListener('change', (e) => readSelectedFile(e.target.files[0]));
    const dropZone = $('dropZone');
    dropZone.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropZone.classList.add('dragover');
    });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropZone.classList.remove('dragover');
      if (e.dataTransfer && e.dataTransfer.files[0]) {
        readSelectedFile(e.dataTransfer.files[0]);
      }
    });

    $('textInput').addEventListener('input', () => {
      const txt = $('textInput').value;
      state.textContent = txt;
      if (txt.trim()) {
        state.fileName = state.fileName && detectInputFormat(state.fileName) === 'md' ? state.fileName : 'questao.md';
        state.fileBase64 = encodeTextBase64(txt);
        state.fileByteSize = txt.length;
      } else if (!($('fileInput').files && $('fileInput').files[0])) {
        state.fileName = '';
        state.fileBase64 = '';
        state.fileByteSize = 0;
      }
      updateFileChip();
    });

    $('presetCalc2').addEventListener('click', () => setQuestionText(PRESETS.calc2.text, PRESETS.calc2.filename));
    $('presetPhysics').addEventListener('click', () => setQuestionText(PRESETS.physics.text, PRESETS.physics.filename));
    $('solveBtn').addEventListener('click', handleSolve);
    $('cancelBtn').addEventListener('click', () => {
      if (state.inFlightController) state.inFlightController.abort();
    });

    const drawer = $('settingsDrawer');
    $('openDrawerBtn').addEventListener('click', () => {
      drawer.hidden = false;
      refreshCosts();
    });
    $('closeDrawerBtn').addEventListener('click', () => { drawer.hidden = true; });
    drawer.addEventListener('click', (e) => {
      if (e.target === drawer) drawer.hidden = true;
    });
    $('refreshCostsBtn').addEventListener('click', refreshCosts);
    $('exportCostsBtn').addEventListener('click', () => {
      if (!state.lastCostSnapshot) return;
      triggerBlobDownload(
        new TextEncoder().encode(JSON.stringify(state.lastCostSnapshot, null, 2)),
        'usage_costs.json',
        'application/json;charset=utf-8'
      );
    });

    refreshHealth();
    refreshCosts();
  }

  const exported = {
    MAX_UPLOAD_BYTES,
    DEFAULT_LOCAL_API,
    detectInputFormat,
    validateUploadFile,
    getApiCandidateBases,
    encodeTextBase64,
    arrayBufferToBase64,
    base64ToUint8Array,
    buildAutoProcessPayload,
    summarizeCostSnapshot,
    formatProviderStatus,
    formatMathAnswerHtml,
    initBrowserUI,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exported;
  } else {
    root.StudySolverApp = exported;
    initBrowserUI();
  }
})(typeof window !== 'undefined' ? window : globalThis);
