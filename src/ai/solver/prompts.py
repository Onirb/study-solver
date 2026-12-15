"""Structured prompts and optional RAG instructional context formatting."""

from __future__ import annotations

from src.ai.schemas import TaskType


def build_prompts(
    *,
    task_type: TaskType,
    chunk_text: str,
    instructions: str | None = None,
    rag_context: list[str] | None = None,
    instructional_mode: bool = True,
) -> tuple[str, str]:
    if task_type == "physics_math_solver":
        pedagogic = (
            " Inclua também 'instructional_tip', 'common_mistake_alert' e 'cited_entry_ids' "
            "(com os IDs [KB:...] usados do contexto) para orientar o estudante."
            if instructional_mode
            else ""
        )
        system_prompt = (
            "Você é um assistente científico e tutor rigoroso para Física, Matemática e Cálculo 1, 2 e 3. "
            "TASK=physics_math_solver. Resolva TODAS as questões e subitens presentes no trecho/imagens "
            "em 'solved_items', na ordem original, sem omitir questões simbólicas ou sem ponto numérico. "
            "Quando uma questão pedir múltiplas respostas numéricas (ex.: Gx(1,2) e Gy(1,2)) ou derivadas parciais distintas, "
            "separe cada subitem em um objeto próprio (ex.: question_id '7a' e '7b'). "
            "Siga as instruções didáticas do documento (ex.: citar a regra de derivação — potência, soma, produto, quociente ou cadeia — "
            "e explicitar qual variável permanece constante em derivadas parciais). "
            "Responda ESTRITAMENTE em JSON válido (escape sempre barras invertidas como '\\\\' dentro das strings JSON) com as chaves 'solved_items' e 'extracted_fields' (lista vazia). "
            "Em cada item de 'solved_items', inclua question_id, topic, statement_summary, formula_used, "
            "numeric_expression, steps, answer_value, unit e confidence: "
            "(1) 'formula_used': notação matemática limpa em LaTeX legível (ex.: '\\frac{\\partial G}{\\partial x} = 2xy^3 - 2y'), "
            "NUNCA wrappers internos como partial(...) ou diff(...); "
            "(2) 'numeric_expression': sintaxe exclusiva do verificador AST — use aritmética segura "
            "(ex.: '2*1*(2**3) - 2*2' ao substituir valores numa derivada já calculada), "
            "'diff(expr, var, x0)' ou 'partial(expr, var, x=x0, y=y0)' passando SEMPRE a função ORIGINAL inteira e o nome real da variável derivada "
            "(nunca passe uma derivada já calculada dentro de partial/diff nem escreva literal 'var'), "
            "'quad(expr, var, a, b)', ou para derivadas simbólicas sem ponto numérico use 'diff_sym(expr, var)' / 'partial_sym(expr, var)' "
            "colocando a expressão resultante limpa em 'answer_value' (ex.: '12*x^2 - 6*x + 2' ou '2*x*y^3 - 2*y'); use null apenas se o item for puramente conceitual/domínio; "
            "(3) 'steps': explique em português; sempre envolva qualquer comando LaTeX inline em '$...$' (ex.: 'aplicamos $\\frac{u\\'v - uv\\'}{v^2}$'); "
            "(4) 'unit': use null para matemática pura (nunca escreva 'adimensional'); respostas textuais e de domínio devem estar em português."
            f"{pedagogic}"
        )
    else:
        system_prompt = (
            "Você é um extrator documental estruturado. "
            "TASK=document_extract. Responda ESTRITAMENTE em JSON válido com as chaves "
            "'extracted_fields' (lista de objetos com key, value, confidence, evidence) e "
            "'solved_items' (lista vazia)."
        )

    sections = [f"TASK={task_type}"]
    if instructions:
        sections.append(f"INSTRUÇÕES DO USUÁRIO:\n{instructions}")
    if rag_context:
        rag_block = "\n---\n".join(rag_context)
        sections.append(f"CONTEXTO AUXILIAR (RAG):\n{rag_block}")
    sections.append(f"TRECHO DO DOCUMENTO:\n{chunk_text}")

    return system_prompt, "\n\n".join(sections)
