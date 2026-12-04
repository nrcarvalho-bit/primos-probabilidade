# primos-probabilidade

Probabilidade de números primos em Python: distribuição hipergeométrica, simulação de Monte Carlo e
a dinâmica da probabilidade condicional em sorteios sem reposição. O código é um pacote testado,
com contratos explícitos (pré-condições, pós-condições e invariantes), e cada execução gera um
manifesto que permite reproduzir e auditar os resultados.

> **Status (v0.1.0):** base finita concluída e expansão para o conjunto infinito implementada
> até $10^7$ (contagem $\pi(x)$, proporção $P_N$, lacunas e resíduos). As espirais de Ulam e
> Sacks estão **planejadas** (ver [Roteiro](#roteiro)).

## O problema

Sorteiam-se $n$ números **sem reposição** do conjunto $\{0, 1, \dots, 100\}$ ($N = 101$ elementos, dos
quais $K = 25$ são primos). Qual é a distribuição do número $X$ de primos sorteados? Comparamos a
resposta exata (hipergeométrica) com uma simulação de Monte Carlo e estudamos como a probabilidade de
o próximo sorteado ser primo muda a cada retirada.

## Resultado principal

Parâmetros de `config/default.yaml`: $n = 10$ sorteios, $100\,000$ simulações, semente $42$.

| k (primos sorteados) | Probabilidade teórica | Frequência simulada | Contagem simulada |
|---:|---:|---:|---:|
| 0 | 4,968 % | 4,858 % | 4 858 |
| 1 | 18,538 % | 18,521 % | 18 521 |
| 2 | 29,443 % | 29,339 % | 29 339 |
| 3 | 26,172 % | 26,242 % | 26 242 |
| 4 | 14,394 % | 14,495 % | 14 495 |
| 5 | 5,109 % | 5,162 % | 5 162 |
| 6 | 1,183 % | 1,197 % | 1 197 |
| 7 | 0,176 % | 0,170 % | 170 |
| 8 | 0,016 % | 0,016 % | 16 |
| 9 | 0,0008 % | 0,000 % | 0 |
| 10 | 0,000017 % | 0,000 % | 0 |

- Média: teórica $nK/N = 2{,}4752$; simulada $2{,}4822$.
- Aderência (qui-quadrado, com categorias agrupadas para esperado $\ge 5$): estatística $4{,}689$,
  $8$ graus de liberdade, $p = 0{,}7902$. **As frequências simuladas foram compatíveis
  com a distribuição hipergeométrica.**
  A fórmula vem da contagem combinatória. A simulação confere a implementação e ilustra
  a variação amostral.
- Sortear 10 primos em 10 tentativas tem probabilidade $1{,}70 \times 10^{-7}$ (cerca de 1 em
  5,9 milhões). Sob o modelo, a chance de observar zero casos nas 100 mil repetições
  independentes era de **98,31%**.

![Probabilidade teórica e simulada](reports/figures/pmf_comparison.png)

A cada retirada, a probabilidade condicional de o próximo ser primo muda. As curvas extremas
(só saem primos / só saem não primos) delimitam o que é possível; trajetórias reais ficam entre elas:

![Dinâmica condicional](reports/figures/conditional_dynamics.png)

Resumo de 20 000 trajetórias simuladas (faixas de variação) e distribuição exata de $p$ na rodada 25:

![Resumo das trajetórias](reports/figures/path_summary.png)

## Teoria em resumo

Cada afirmação é classificada: **TEOREMA** (demonstrado), **CONJECTURA**, **heurística** ou
**OBSERVAÇÃO EMPÍRICA** (vista em simulação, sem prova).

**TEOREMA (hipergeométrica).** Para $N$ elementos, $K$ primos e $n$ sorteios sem reposição,

$$P(X = k) = \frac{\binom{K}{k}\binom{N-K}{n-k}}{\binom{N}{n}}, \qquad
E[X] = n\frac{K}{N}, \qquad
\mathrm{Var}(X) = n\frac{K}{N}\Big(1-\frac{K}{N}\Big)\frac{N-n}{N-1}.$$

Para $N = 101$, $K = 25$, $n = 10$: $\mathrm{Var}(X) = 1{,}6949$, contra $1{,}8626$ da binomial
(com reposição); o fator de correção de população finita é $0{,}91$.

**TEOREMA (permutabilidade).** Em sorteios sem reposição, a probabilidade incondicional de a
$r$-ésima retirada ser prima é $K/N$ para todo $r$. Com $b_r$ primos já sorteados antes da rodada
$r$, a probabilidade condicional é $p_r = (K - b_r)/(N - (r-1))$, e $b_r$ é hipergeométrico
$(N, K, r-1)$. Daí $E[p_r] = K/N$ e $\mathrm{Var}(p_r) = \mathrm{Var}(b_r)/(N-(r-1))^2$.

## Instalação

Requer Python 3.10 ou superior (desenvolvido e testado em Python 3.14.4, WSL2/Ubuntu; outras versões
não foram testadas).

    git clone https://github.com/nrcarvalho-bit/primos-probabilidade.git
    cd primos-probabilidade
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -e ".[dev,notebooks]"

Para usar as versões fixadas no desenvolvimento: `pip install -r requirements.txt`.

## Como usar

Gerar figuras, tabela e manifesto a partir de `config/default.yaml`:

    python scripts/run_prototype.py
    python -m primos_prob             # equivalente; também: counting, structure, all

Saídas em `reports/`: `figures/*.png`, `resultados_prototipo.csv` e `manifest.yaml`. Para outra
configuração: `python scripts/run_prototype.py --config meu.yaml --out minha_pasta`.

Explorar passo a passo (teoria, incerteza da simulação, qui-quadrado, trajetórias):
`notebooks/01_primes_probability.ipynb`.

Usar o pacote em Python:

    import numpy as np
    from primos_prob.primes import primes_up_to
    from primos_prob.theory import hypergeom_pmf
    from primos_prob.simulation_fast import simulate_prime_counts_direct

    hypergeom_pmf(3, 101, 25, 10)      # P(X = 3) exata
    rng = np.random.default_rng(42)    # o gerador é sempre injetado, nunca criado dentro das funções
    simulate_prime_counts_direct(101, 25, 10, 100_000, rng)

## Reprodutibilidade

- **Semente e parâmetros** ficam em `config/default.yaml`; todo gerador aleatório recebe essa semente.
- **Referência do protótipo:** `tests/reference/prototipo_01.json` guarda as contagens do notebook
  original. Um teste de regressão exige que o pacote reproduza essas contagens **exatamente**.
- **Manifesto** (`reports/manifest.yaml`): versões de Python e bibliotecas, commit do Git (e se havia
  alterações), parâmetros, resumo dos resultados e SHA-256 de cada arquivo gerado.
- A tabela CSV reproduz byte a byte com a mesma configuração. Os hashes das imagens PNG podem variar
  com a versão do matplotlib e das fontes instaladas.

## Estrutura do repositório

| Caminho | Conteúdo |
|---|---|
| `src/primos_prob/primes.py` | primalidade e crivo (`is_prime`, `primes_up_to`) |
| `src/primos_prob/theory.py` | hipergeométrica (pmf e média) e probabilidade condicional |
| `src/primos_prob/stats.py` | variâncias, correção de população finita, erro-padrão, escores z, qui-quadrado |
| `src/primos_prob/simulation.py` | simulação de referência (o laço do protótipo) |
| `src/primos_prob/simulation_fast.py` | versão vetorizada e amostragem direta |
| `src/primos_prob/trajectories.py` | trajetórias da probabilidade condicional |
| `src/primos_prob/path_analysis.py` | resumo das trajetórias e lei exata de $p_r$ |
| `src/primos_prob/plotting.py`, `plotting_paths.py` | gráficos (recebem resultados prontos) |
| `src/primos_prob/experiment.py`, `manifest.py` | configuração, execução e manifesto |
| `src/primos_prob/prime_counting.py`, `plotting_counting.py`, `counting_experiment.py` | π(x), Li(x), P_N e a figura/tabela de contagem |
| `src/primos_prob/prime_structure.py`, `plotting_structure.py`, `structure_experiment.py` | lacunas, gêmeos, resíduos, viés de Chebyshev |
| `src/primos_prob/cli.py`, `__main__.py` | linha de comando (`python -m primos_prob`) |
| `src/primos_prob/_validation.py` | validação de entradas (contratos) |
| `scripts/` | `run_prototype.py`, `run_counting.py`, `run_structure.py` (execução) e `make_reference.py` (gera a referência) |
| `tests/` | testes automatizados e referência numérica |
| `notebooks/` | estudo interativo |
| `docs/` | especificação, uso de IA, ética/segurança e análise dos gráficos |
| `.github/workflows/` | integração contínua (ruff e pytest) |

Medido no ambiente de desenvolvimento (WSL2), para $100\,000$ simulações: o laço de referência leva
cerca de 6,9 s; a versão vetorizada, 0,24 s; a amostragem direta, 0,010 s. As versões rápidas
consomem o gerador de outra forma e, por isso, **não** reproduzem as mesmas contagens; são validadas
estatisticamente (qui-quadrado contra a hipergeométrica), e a de referência continua sendo o laço.

## Contagem e estrutura dos primos (conjunto infinito)

Não existe probabilidade uniforme sobre os naturais. A pergunta passa a ser: qual é o limite da
proporção $P_N = \pi(N)/N$ de primos em $\{1, \dots, N\}$? Pelo teorema dos números primos,
$P_N \sim 1/\ln N \to 0$ (**TEOREMA**), e a proporção ainda é de 6,6 % em $N = 10^7$.

    python scripts/run_counting.py    # pi(x), P_N, x/ln x, Li(x): figura contagem_primos.png
    python scripts/run_structure.py   # lacunas, resíduos, Chebyshev: figura estrutura_primos.png

Cada execução grava figura, tabela CSV e manifesto em `reports/`. As tabelas, a análise de cada
gráfico e a classificação de cada afirmação (TEOREMA, CONJECTURA, heurística, OBSERVAÇÃO EMPÍRICA)
estão em [`docs/analise_graficos.md`](docs/analise_graficos.md).

## Contratos e testes

Cada função pública documenta pré-condições, pós-condições, invariantes e erros. Entradas inválidas
levantam `TypeError` ou `ValueError` explícitos, sem correção silenciosa. Aceitam-se `int` e inteiros do NumPy (por exemplo,
`numpy.int64`); `bool` e `float` são recusados.

    pytest -q                         # suíte completa
    pytest -q -m 'not slow'           # verificações rápidas
    ruff check .
    ruff format --check src scripts tests

## Limitações

- O sorteio simulado é **finito** (inteiros de `lower` a `upper`). Não há distribuição uniforme
  sobre todos os naturais; para o conjunto infinito o projeto estuda densidades e limites
  ($P_N$, $\pi(x)$, lacunas, resíduos), e só **até $10^7$**: isso não demonstra comportamento
  assintótico.
- As conjecturas citadas (hipótese de Riemann, Cramér, Hardy–Littlewood) aparecem como
  referência e nunca como fato; dados finitos não as demonstram.
- Resultados de simulação têm erro de Monte Carlo; os testes estatísticos usam limiares de tolerância,
  e não provas.

## Roteiro

**Implementado e testado** (cada afirmação classificada em
[`docs/analise_graficos.md`](docs/analise_graficos.md)):

1. $\pi(x)$ contra $x/\ln x$ e $\mathrm{Li}(x)$, e a proporção $P_N = \pi(N)/N$.
2. Lacunas entre primos consecutivos, primos gêmeos e lacunas recordes.
3. Resíduos módulo $m$ (teorema de Dirichlet) e viés de Chebyshev.
4. Linha de comando (`python -m primos_prob`) e integração contínua (GitHub Actions: ruff e pytest).

**Planejado, ainda não implementado:**

5. Espirais de Ulam e Sacks (observação empírica; conjectura de Bateman–Horn).

## Uso de IA, ética e segurança

O projeto foi desenvolvido com assistência de IA (Claude e, em edições pontuais, Cline com Gemini).
Como a IA foi usada, o que foi verificado e quais erros foram encontrados estão em
[`docs/ai_usage.md`](docs/ai_usage.md); regras para agentes em [`AGENTS.md`](AGENTS.md); privacidade,
segurança e honestidade científica em [`docs/etica_e_seguranca.md`](docs/etica_e_seguranca.md). A
especificação está em [`docs/specs/project_spec.md`](docs/specs/project_spec.md).

## Licença e autoria

MIT (arquivo [`LICENSE`](LICENSE)). Autor: Nicolas Resende Carvalho.
