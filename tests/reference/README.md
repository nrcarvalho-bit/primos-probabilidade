# Referência numérica do protótipo 01

Arquivos: `prototipo_01.json` (precisão total, com parâmetros e versões) e
`prototipo_01.csv` (tabela por k).

Gerados por `python scripts/make_reference.py`, que repete exatamente a lógica do
notebook `01_primes_probability.ipynb` (seed 42, 100.000 simulações, 10 sorteios sem
reposição em 0..100). O script confere as contagens com as do notebook original e não
grava nada se divergirem.

Esta referência serve para os testes de regressão da refatoração. Só deve ser
regenerada de propósito, com justificativa registrada no CHANGELOG.