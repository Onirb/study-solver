# Study Solver

[![CI](https://github.com/Onirb/study-solver/actions/workflows/ci.yml/badge.svg)](https://github.com/Onirb/study-solver/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

Aplicação E2E para estudo e resolução passo a passo de listas e questões de Cálculo, Física e Matemática com verificação simbólica/numérica e exportação em PDF via LaTeX.

> **English summary:** End-to-end STEM problem solver that ingests PDFs, images, DOCX, Markdown, and LaTeX files, retrieves offline SQLite FTS5 study notes, routes across configured cloud/local LLMs with fallback, AST-verifies symbolic/numeric answers, and exports compiled LaTeX PDFs alongside a KaTeX web UI.

## Visão geral

| Foco | Evidência |
| --- | --- |
| Entrada & parsing | Suporte a `PDF` (nativo/escaneado), imagens, `DOCX`, `MD`, `TXT` e `TEX` via PyMuPDF e `python-docx` |
| Roteamento & RAG | Descoberta automática de provedores configurados (`auto`), fallback entre modelos/provedores e consulta offline SQLite FTS5 |
| Verificação matemática | Conferência AST para expressões numéricas (`eval`, `diff`, `partial`, `quad`) e derivadas simbólicas (`diff_sym`, `partial_sym`) |
| Saída & observabilidade | Compilação `.tex → PDF` (`xelatex`/`pdflatex` ou fallback PyMuPDF), UI web com KaTeX, logs JSON seguros e tabela de custos SQLite |

```mermaid
flowchart LR
  A[PDF / Imagem / DOCX / MD / TEX] --> B[PyMuPDF / python-docx]
  B --> C[RAG SQLite FTS5]
  C --> D[Auto Router: Gemini / Groq / OpenRouter / OpenAI / Ollama / Mock]
  D --> E[Verificador AST]
  E --> F[XeLaTeX / PDF + Interface Web KaTeX]
```

## Principais recursos

- **Leitura multi-formato**: `PDF` (nativo e escaneado), imagens (`PNG`, `JPG`, `WEBP`), `DOCX`, `MD`, `TXT` e `TEX` via PyMuPDF e `python-docx`.
- **Roteamento automático (`provider="auto"`)**: descobre dinamicamente apenas provedores configurados com chave (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`) e o daemon local `ollama` (`http://127.0.0.1:11434`), com `mock` determinístico como último fallback.
- **RAG offline em SQLite FTS5**: consulta automática em `runs/calculo_kb/knowledge.sqlite` (quando presente) com citações `[KB:...]`.
- **Verificação matemática AST**: confere expressões numéricas (`eval`, `diff`, `partial`, `quad`) e derivadas simbólicas (`diff_sym`, `partial_sym`) por diferenças finitas antes de aprovar a resposta.
- **Interface web enxuta (`web/`)**: upload por arrastar/colar, renderização matemática com KaTeX (degradação limpa offline), foco opcional, botões diretos para baixar PDF e `.tex`, e gaveta discreta de custos/quotas em tempo real (`/v1/costs`).
- **Compilação `.tex → PDF`**: usa `xelatex`/`pdflatex` (MiKTeX/TeX Live) quando instalado e cai com segurança para `pymupdf_story_fallback` se não houver compilador LaTeX no ambiente.

## Configuração rápida (Windows / PowerShell)

```powershell
# 1) Criar ambiente virtual e instalar dependências
py -3.12 -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt pytest

# 2) Configurar variáveis opcionais (nunca versionar chaves)
Copy-Item .env.example .env
# Exemplo na sessão atual para Gemini ou Ollama:
$env:GEMINI_API_KEY = "SUA_CHAVE_AQUI"

# 3) Iniciar servidor local + interface web (http://127.0.0.1:8787)
.\.venv\Scripts\python.exe -m cli.main serve --port 8787
```

### Linux / macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest
cp .env.example .env
# Opcional: export GEMINI_API_KEY="SUA_CHAVE_AQUI"
python -m cli.main serve --port 8787
```

## Comandos da CLI

```powershell
# Resolver documento usando roteamento automático + RAG + saída PDF
.\.venv\Scripts\python.exe -m cli.main run caminho\lista.pdf --provider auto --use-rag --output-format pdf --save-doc saida.pdf

# Ingerir materiais de estudo (PDF/DOCX/MD/TEX/JSON) na base SQLite FTS5
.\.venv\Scripts\python.exe -m cli.main ingest pasta_materiais --kb-path runs\calculo_kb\knowledge.sqlite --discipline calculo_2

# Consultar estatísticas do RAG e tabela de custos/quotas
.\.venv\Scripts\python.exe -m cli.main kb-stats --kb-path runs\calculo_kb\knowledge.sqlite
.\.venv\Scripts\python.exe -m cli.main costs

# Avaliar suíte reservada de questões
.\.venv\Scripts\python.exe -m cli.main eval runs\calculo_kb\eval_calculo2_real.json --kb-path runs\calculo_kb\knowledge.sqlite --use-rag --provider auto
```

## Privacidade, dados locais e CI

- `.gitignore` exclui `.venv/`, `.env*`, `runs/`, `base/` e qualquer arquivo `*.sqlite*` ou `*.db`.
- O log JSON (`SafeJsonLogger`) e o banco de custos (`usage_costs.sqlite`) registram apenas metadados técnicos e contagens de tokens/custos, sem corpo de documento ou chaves de API.
- O workflow em `.github/workflows/ci.yml` executa `pytest tests -v` (Python 3.12) e `node --test tests/web.test.mjs` (Node 22) em `push` e `pull_request` para `develop` e `main`.

## Fluxo Git (Git Flow)

- `main`: branch estável de produção (recebe apenas PRs validados vindos de `develop` ou `hotfix/*`).
- `develop`: branch contínua de integração e testes (recebe PRs de `feature/*` e `fix/*`).

```powershell
# 1) Criar uma nova feature a partir de develop
git checkout develop
git pull origin develop
git checkout -b feature/nome-curto

# 2) Subir e abrir PR feature/* -> develop (CI roda no PR)
git push -u origin feature/nome-curto

# 3) Após validar em develop, abrir PR develop -> main no GitHub
```

## Licença

[MIT](LICENSE)
