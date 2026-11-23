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
