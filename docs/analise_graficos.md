# Análise dos gráficos

Rótulos usados em todo o documento: **TEOREMA** (demonstrado), **CONJECTURA** (não demonstrada),
**heurística** (modelo plausível, não demonstrado) e **OBSERVAÇÃO EMPÍRICA** (vista nos dados,
sem prova). Os números vêm de `reports/` (gerados por `scripts/run_prototype.py`,
`scripts/run_counting.py` e `scripts/run_structure.py`, com `seed = 42` quando há sorteio).

## 1. Tabela comparativa dos cinco gráficos

| Gráfico (`reports/figures/`) | Pergunta que responde | Tipo | Entrada | Evidência principal | O que não mostra |
|---|---|---|---|---|---|
| `pmf_comparison.png` | A simulação reproduz a lei hipergeométrica do número de primos em 10 sorteios? | barras lado a lado (teórico × simulado) | 100 000 simulações em {0..100}, sem reposição | maior diferença de 0,11 ponto percentual; qui-quadrado p = 0,79 | a dependência entre rodadas; só a contagem final |
| `conditional_dynamics.png` | Quanto a chance do próximo ser primo pode mudar ao longo dos sorteios? | linhas (envelope extremo) | K = 25, N = 101, rodadas 1 a 25 | com reposição é constante (24,75 %); sem reposição varia de 1,30 % a 32,47 % | o que acontece tipicamente: mostra só os extremos |
| `path_summary.png` | Como se distribuem as trajetórias reais dessa chance? | faixas de quantis + histograma | 20 000 trajetórias de 25 rodadas | média na última rodada 24,76 % contra K/N = 24,75 % | o efeito de uma única trajetória (só 4 exemplos) |
| `contagem_primos.png` | Quantos primos há até x e qual a proporção deles? | 4 painéis (log-log, semilog) | π(x) exata até 10⁷ | Li(x) erra 0,05 % em 10⁷, x/ln x erra 6,6 % | qualquer afirmação para x > 10⁷ |
| `estrutura_primos.png` | Como os primos se espaçam e se distribuem em classes? | 4 painéis (histograma, recordes, pontos, passeio) | primos até 10⁷ | lacunas recordes idênticas à lista clássica; classes equilibradas a 0,1 % | o comportamento assintótico (só dados finitos) |

Os três primeiros tratam do **sorteio finito** (o protótipo). Os dois últimos tratam do
**conjunto infinito**, por meio de limites e densidades.

## 2. Gráfico a gráfico

### 2.1 `pmf_comparison.png`

| k (primos sorteados) | teórico (%) | simulado (%) | diferença (pontos percentuais) |
|---:|---:|---:|---:|
| 0 | 4,968 | 4,858 | 0,110 |
| 1 | 18,538 | 18,521 | 0,017 |
| 2 | 29,443 | 29,339 | 0,104 |
| 3 | 26,172 | 26,242 | 0,070 |
| 4 | 14,394 | 14,495 | 0,101 |
| 5 | 5,109 | 5,162 | 0,053 |
| 6 | 1,183 | 1,197 | 0,014 |
| 7 | 0,176 | 0,170 | 0,006 |
| 8 | 0,0160 | 0,0160 | 0,00004 |
| 9 | 0,00081 | 0 | 0,0008 |
| 10 | 0,000017 | 0 | 0,00002 |

- **TEOREMA.** O número de primos em 10 sorteios sem reposição de {0..100} (N = 101, K = 25)
  segue a hipergeométrica. A média é n·K/N = 2,4752 e a variância é 1,6949, menor que a da
  binomial (1,8626) pelo fator (N − n)/(N − 1) = 0,91.
- **OBSERVAÇÃO EMPÍRICA.** A média simulada é 2,48215 (diferença de 0,0070, cerca de 1,7 erros
  padrão). A distância de variação total entre as duas distribuições é 0,0024. O teste
  qui-quadrado, com as caudas de frequência esperada baixa agrupadas, dá estatística 4,689 com
  8 graus de liberdade e p = 0,790: a simulação **não é rejeitada**.
- **Cauda.** P(X ≥ 9) = 8,25·10⁻⁶ pela teoria, ou seja, cerca de 0,8 ocorrência esperada em
  100 000 simulações. Observar 0 é compatível.
- **Limite.** Não rejeitar não prova que o modelo está certo: só diz que 100 000 simulações
  não distinguem a simulação da teoria. Uma única semente (42) foi usada.

### 2.2 `conditional_dynamics.png`

Probabilidade de a r-ésima retirada ser prima, dados os resultados anteriores (em %). A linha
de baixo supõe que **todas** as retiradas anteriores foram primos; a de cima, que **nenhuma** foi.

| rodada r | só primos antes (mínimo) | com reposição | só não-primos antes (máximo) |
|---:|---:|---:|---:|
| 1 | 24,75 | 24,75 | 24,75 |
| 2 | 24,00 | 24,75 | 25,00 |
| 5 | 21,65 | 24,75 | 25,77 |
| 10 | 17,39 | 24,75 | 27,17 |
| 25 | 1,30 | 24,75 | 32,47 |

- **TEOREMA.** Dado que b primos já saíram em r − 1 retiradas, a próxima é prima com
  probabilidade (K − b)/(N − (r − 1)). O mínimo ocorre com b = r − 1 e o máximo com b = 0.
- **Interpretação.** Sem reposição, o sorteio "tem memória": a chance muda a cada retirada.
  Com reposição ela é constante e igual a K/N.
- **Limite.** Os extremos são eventos raríssimos (na rodada 25, "24 primos seguidos"). O
  gráfico dá o envelope, não o comportamento típico. Por isso existe o `path_summary`.

### 2.3 `path_summary.png`

| grandeza | valor |
|---|---|
| trajetórias simuladas | 20 000, de 25 rodadas |
| média das trajetórias na rodada 25 | 24,764 % |
| K/N | 24,752 % |
| diferença | 0,011 ponto percentual |

- **TEOREMA (permutabilidade).** Em sorteios sem reposição, a r-ésima retirada é prima com
  probabilidade K/N para todo r, e a média da probabilidade condicional é K/N. A faixa central
  do gráfico se concentra em torno de K/N.
- **OBSERVAÇÃO EMPÍRICA** (notebook, seção 4.5): o maior |z| das médias é 0,96, a razão entre
  a variância simulada e a exata na última rodada é 0,997 e o qui-quadrado dá p = 0,8465.
- **Limite.** As trajetórias vivem em uma rede de dois resultados por passo (+0,25 ou −0,75
  ponto percentual no início). A aparência de "malha" nas trajetórias sobrepostas é
  matematicamente correta, e é por isso que o gráfico usa faixas de quantis e a lei exata.

### 2.4 `contagem_primos.png`

[Figura de contagem revisada (PNG)](figuras/contagem_primos.png)

| x | π(x) | P_N = π(N)/N (%) | 1/ln N (%) | erro de x/ln x | erro de Li(x) |
|---:|---:|---:|---:|---:|---:|
| 10 | 4 | 40,00 | 43,43 | +8,57 % | +28,01 % |
| 10² | 25 | 25,00 | 21,71 | −13,14 % | +16,32 % |
| 10³ | 168 | 16,80 | 14,48 | −13,83 % | +5,10 % |
| 10⁴ | 1 229 | 12,29 | 10,86 | −11,66 % | +1,31 % |
| 10⁵ | 9 592 | 9,592 | 8,686 | −9,45 % | +0,383 % |
| 10⁶ | 78 498 | 7,850 | 7,238 | −7,79 % | +0,164 % |
| 10⁷ | 664 579 | 6,646 | 6,204 | −6,64 % | +0,051 % |

- **TEOREMA (números primos).** π(x) ~ x/ln x. Logo P_N = π(N)/N ~ 1/ln N → 0: o conjunto dos
  primos tem **densidade natural 0**. **OBSERVAÇÃO EMPÍRICA.** Em 10⁷, π(x)/(x/ln x) ≈ 1,07.
- **TEOREMA.** π(x) = Li(x) + O(x·exp(−c·√ln x)).
- **OBSERVAÇÃO EMPÍRICA.** Li(x) é muito melhor que x/ln x (0,05 % contra 6,6 % em 10⁷).
  Entre 2 657 e 10⁷ vale Li(x) > π(x) em todos os pontos testados, e |Li − π| fica abaixo de
  √x·ln x/(8π). Em 10⁷, Li − π = 338.
- **TEOREMA condicional (Schoenfeld, 1976).** Sob a hipótese de Riemann, que segue como
  **CONJECTURA**, |π(x) − li(x)| < √x·ln x/(8π) para x ≥ 2 657. No painel (d), a linha
  pontilhada representa essa cota para a integral usual li(x). A curva azul mostra
  |Li(x) − π(x)|, com Li(x) = li(x) − li(2). A comparação entre as curvas é uma
  **OBSERVAÇÃO EMPÍRICA** nos pontos do intervalo calculado. **TEOREMA (Littlewood).**
  A diferença entre π(x) e li(x) muda de sinal infinitas vezes.
- **Resposta à pergunta do projeto.** Não existe probabilidade uniforme sobre os números
  naturais (não há medida de probabilidade σ-aditiva que dê o mesmo peso a todos). Em vez
  disso estudam-se os limites de P_N: aqui P_N tende a 0, decaindo como 1/ln N.
  **heurística (modelo de Cramér):** tratar cada n como primo "com probabilidade" 1/ln n
  explica a contagem Li(x), mas é um modelo, não um sorteio real.
- **Limite.** Tudo até 10⁷; nada é provado para x maior por estes dados.

### 2.5 `estrutura_primos.png`

[Figura de estrutura revisada (PNG)](figuras/estrutura_primos.png) ·
[Versão em PDF](figuras/estrutura_primos.pdf)

| grandeza (primos até 10⁷) | valor |
|---|---|
| número de primos | 664 579 |
| lacuna média | 15,047 (ln 10⁷ = 16,12) |
| maior lacuna | 154, começando em 4 652 353 |
| lacunas recordes | 22, idênticas à lista clássica |
| maior razão g/(ln p)² nos recordes com p ≥ 1000 | 0,703 |
| média de g/ln p (p ≥ 1000) | 1,0005 |
| desvio-padrão de g/ln p | 0,829 (exponencial de média 1: 1) |
| pares de primos gêmeos | 58 980 |
| estimativa de Hardy-Littlewood | 58 754 (erro de −0,38 %) |
| maior desvio de uma classe de resíduo (m = 3, 4, 8, 10) | 0,101 % (m = 8, classe 1) |
| primeira inversão de Chebyshev (mod 4) | p = 26 861 |
| π(x; 4, 3) − π(x; 4, 1) em 10⁷ | 218 |

- **(a) Lacunas.** Para $x \ge 3$, a média exata das lacunas acumuladas até $x$ é
  $\frac{p_{\pi(x)} - 2}{\pi(x) - 1}$, com $p_{\pi(x)}$ o maior primo $\le x$. A soma
  das lacunas consecutivas é telescópica. Pelo **TEOREMA dos números primos**, essa média
  é assintótica a $\ln x$ quando $x \to \infty$. **heurística (Cramér):** g/ln p seguiria
  uma exponencial de média 1. **OBSERVAÇÃO EMPÍRICA:** a média é 1,0005, mas o
  desvio-padrão é 0,83, menor que 1: as lacunas reais são **mais regulares** que o modelo
  aleatório simples até 10⁷. O histograma é "dentado" porque as lacunas são inteiros pares.
- **(b) Lacunas recordes.** **TEOREMA:** há lacunas arbitrariamente grandes. **CONJECTURA
  (Cramér):** limsup g/(ln p)² = 1. **OBSERVAÇÃO:** as razões dos recordes com p ≥ 1000 ficam
  abaixo de 0,71. **CONJECTURA:** infinitos primos gêmeos (e a fórmula de Hardy-Littlewood
  acima); não se sabe sequer se há infinitos.
- **(c) Resíduos.** O **teorema de Dirichlet** garante infinitos primos em cada classe
  $a$ módulo $m$ com $\gcd(a,m)=1$. Para $m$ fixo, a proporção limite $1/\varphi(m)$ dos
  primos nessa classe vem do **teorema dos números primos em progressões aritméticas**:
  $\pi(x;m,a)/\pi(x) \to 1/\varphi(m)$ quando $x \to \infty$.
  **OBSERVAÇÃO EMPÍRICA.** Até 10⁷, o desvio máximo foi menor que 0,11 % nos módulos avaliados.
- **(d) Viés de Chebyshev.** **OBSERVAÇÃO:** há mais primos 4k+3 que 4k+1 em 99,95 % dos primos
  ímpares até 10⁷. **TEOREMA (Littlewood):** a diferença muda de sinal infinitas vezes; a
  primeira inversão é em 26 861 (Leech, 1957). **TEOREMA CONDICIONAL** (Rubinstein e Sarnak,
  supõe hipóteses abertas): a densidade logarítmica dos x com 4k+3 na frente é cerca de 99,59 %.
- **Limite.** Dados finitos não demonstram nenhuma das conjecturas citadas.

## 3. O que este projeto não faz (planejado)

- Gráficos de Ulam e de Sacks (padrões em espiral): planejados, **não implementados**.
- Nenhum resultado vale além de 10⁷; os testes que verificam valores clássicos
  (π(10ᵏ), lacunas recordes, gêmeos, inversão de Chebyshev) garantem só o que foi calculado.
- Os p-valores usam uma única semente (42); a calibração com muitas sementes não está no repositório.

## 4. Como reproduzir

```bash
python scripts/run_prototype.py   # figuras 1 a 3 e manifest.yaml
python scripts/run_counting.py    # figura 4 e manifest_contagem.yaml
python scripts/run_structure.py   # figura 5 e manifest_estrutura.yaml
pytest -q
```
