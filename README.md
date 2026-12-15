# Study Solver

Aplicação E2E para resolução passo a passo de questões e listas de Cálculo, Física e Matemática com:

- Leitura multi-formato (`PDF`, imagens `PNG/JPG/WEBP`, `DOCX`, `MD`, `TXT`, `TEX`) via PyMuPDF e `python-docx`.
- Recuperação RAG offline em SQLite FTS5 (`runs/calculo_kb/knowledge.sqlite`).
- Roteamento automático (`provider="auto"`) apenas entre provedores disponíveis na máquina/ambiente:
  - `gemini` (`GEMINI_API_KEY`)
  - `groq` (`GROQ_API_KEY`)
  - `openrouter` (`OPENROUTER_API_KEY`)
  - `ollama` local (`http://127.0.0.1:11434`, ex.: `phi4-mini:3.8b`)
  - `openai` (`OPENAI_API_KEY`)
  - `mock` determinístico como último fallback.
- Coerção tolerante de saída JSON + reparo de barras LaTeX + verificação matemática AST (`eval`, `diff`, `partial`, `quad`, `diff_sym`, `partial_sym`).
- Geração automática de caderno `.tex` e compilação nativa em `.pdf` via MiKTeX (`xelatex`/`pdflatex`, com fallback PyMuPDF Story).
- Telemetria de custos e quotas em tempo real em SQLite (`runs/telemetry/usage_costs.sqlite`), fora do Git.
- Interface web enxuta em `web/` servida diretamente em `http://127.0.0.1:8787`.

## Uso rápido (Windows / PowerShell)

```powershell
# 1) Ativar ambiente local e iniciar o servidor (com auto-descoberta de Ollama/APIs e RAG)
.\.venv\Scripts\python.exe -m cli.main serve --port 8787 --kb-path runs\calculo_kb\knowledge.sqlite --cost-db-path runs\telemetry\usage_costs.sqlite
```

Abra `http://127.0.0.1:8787` no navegador, arraste seu PDF/imagem ou cole a questão e clique em **Resolver**.

## Comandos da CLI

```powershell
# Resolver arquivo localmente com Ollama ou modo automático
.\.venv\Scripts\python.exe -m cli.main run caminho\lista.pdf --provider auto --use-rag --output-format pdf --save-doc saida.pdf

# Ver estatísticas da base RAG SQLite FTS5
.\.venv\Scripts\python.exe -m cli.main kb-stats --kb-path runs\calculo_kb\knowledge.sqlite

# Ver tabela de custos e quotas em tempo real
.\.venv\Scripts\python.exe -m cli.main costs

# Avaliar suíte reservada de questões
.\.venv\Scripts\python.exe -m cli.main eval runs\calculo_kb\eval_calculo2_real.json --kb-path runs\calculo_kb\knowledge.sqlite --use-rag --provider auto
```

## Testes

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
node --test tests/web.test.mjs
```
