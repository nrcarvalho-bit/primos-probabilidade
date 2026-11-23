# primos-probabilidade

Probabilidade de números primos em Python: distribuição hipergeométrica, simulação de
Monte Carlo e comportamento assintótico (densidade de primos, aproximadamente 1/ln N).

> Status: em desenvolvimento.

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,notebooks]"
```

## Estrutura

- `src/primos_prob/`: código reutilizável (pacote instalável).
- `notebooks/`: estudos e exploração.
- `tests/`: testes (`pytest`) e referência numérica do protótipo.
- `config/`: parâmetros dos experimentos.
- `reports/`: figuras e resultados gerados.


## Documentação

- `docs/specs/project_spec.md`: especificação (objetivo, entradas, saídas, contratos, critérios de aceite).
- `docs/ai_usage.md`: como a IA foi usada e como o código foi verificado.
- `docs/etica_e_seguranca.md`: privacidade, segurança e honestidade científica.
- `AGENTS.md`: regras para agentes de IA (escopo e proteção de dados).
