## Fluxo de promoção

- [ ] `feature/*` ou `fix/*` → `develop` (integração e testes)
- [ ] `develop` → `main` (produção / release)
- [ ] `hotfix/*` → `main` (correção emergencial, replicar em `develop`)

## Resumo objetivo



## Checklist de validação

- [ ] `.\.venv\Scripts\python.exe -m pytest tests -v` passou localmente
- [ ] `node --test tests/web.test.mjs` passou localmente
- [ ] Conferido `git status`: nenhum `.env`, chave de API, `.sqlite*` ou conteúdo em `runs/` / `base/` incluído
- [ ] (Se promoção para `main`) Alteração já integrada e testada em `develop`
