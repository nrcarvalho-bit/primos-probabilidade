# Especificação do projeto

Projeto: `primos-probabilidade` (pacote `primos_prob`)
Versão desta especificação: 0.2 (revisada em 03/12/2026)
Trilha: Pesquisa (script e pipeline científico organizado)

> Esta especificação é a fonte da verdade do projeto (desenvolvimento orientado por
> especificação). Se o escopo mudar, atualize este documento primeiro.

## 1. Contexto e problema

Eu comecei o projeto pensando em um problema ("Qual é a probabilidade de cair um número
primo em um conjunto de números de 0 a 100, sem reposição?"). Com base nisso, levei o
problema para a computação para extrair dados sobre números primos e estudar sobre eles.
Com isso, quis expandir para o conjunto infinito dos números naturais e comparar gráficos
e dados com várias outras teorias.

Estudar a probabilidade de um número ser primo exige cruzar teoria (Teorema dos Números
Primos, Dirichlet, modelos probabilísticos) com verificação numérica. Materiais costumam
trazer fórmulas sem validação reproduzível, ou códigos soltos em notebooks sem testes.
Este projeto entrega um pipeline reproduzível, testado e documentado que compara cada
resultado teórico com dados computados.

## 2. Objetivo e metas

**Objetivo geral.** Estudar a probabilidade de um número ser primo, do caso finito
(protótipo) ao comportamento assintótico, e comparar cada resultado teórico com dados
computados, usando código limpo, testado e reproduzível.

| Meta | Descrição |
|---|---|
| M1 | Refatorar o protótipo (primos em {0..100}, sem reposição) sem mudar seus resultados |
| M2 | Função π(x), densidade π(N)/N e comparação com N/ln N e Li(x) |
| M3 | Lacunas entre primos e comparação com o modelo de Cramér |
| M4 | Resíduos modulares e equidistribuição entre classes (Dirichlet) |
| M5 | Espirais de Ulam e de Sacks, com densidade de primos por diagonal (planejada; não implementada na v0.1.0) |
| M6 | Entrega: testes, manifesto, README, documentos de IA e de ética, relatório |

## 3. Formulação matemática

**Convenção.** Para a parte assintótica, o espaço amostral é Ω_N = {1, …, N}, com sorteio
uniforme, e P_N = π(N)/N é a probabilidade de o número sorteado ser primo. O protótipo usa
Ω = {0, …, 100}, com N = 101 e K = 25 primos (0 e 1 entram no espaço amostral por escolha
de modelagem e não são primos). Em {1, …, 100} teríamos N = 100 e P = 25%.

**Por que não há "probabilidade em um conjunto infinito" direta.** Não existe distribuição
uniforme (contavelmente aditiva) sobre os inteiros positivos. Por isso estudamos P_N quando
N cresce.

Cada afirmação teórica do projeto recebe um rótulo e uma verificação:

| Afirmação | Status | Verificação no projeto |
|---|---|---|
| X (nº de primos em n sorteios sem reposição) tem distribuição hipergeométrica | Teorema | Soma das probabilidades = 1; comparação com Monte Carlo |
| E[X] = nK/N e Var[X] = n (K/N)(1 − K/N)(N − n)/(N − 1) | Teorema | Teste numérico |
| O r-ésimo sorteio é primo com probabilidade K/N, para todo r | Teorema (simetria) | Simulação; trajetórias |
| P_N = π(N)/N tende a 0, com taxa de ordem 1/ln N | Teorema (consequência do TNP) | Gráfico de P_N contra 1/ln N |
| π(x) ~ x/ln x (Teorema dos Números Primos; Hadamard e de la Vallée Poussin, 1896) | Teorema | Tabela de π(N) / (N/ln N) |
| π(x) ~ Li(x); erro de ordem √x ln x | Assintótica: teorema. Termo de erro: SOB a Hipótese de Riemann (não demonstrada) | Erro relativo contra Li(x) |
| A média das lacunas consecutivas acumuladas até x é assintótica a ln x | Teorema (consequência do TNP) | Tabela de lacunas |
| A distribuição das lacunas é aproximada pelo modelo de Cramér (1936) | Heurística, com falhas conhecidas (Maier, 1985; paridade) | Comparação reportando as discrepâncias |
| Lacunas g_n = O((ln p_n)²) | Conjectura (Cramér) | Apenas observada, nunca afirmada |
| Dirichlet (1837): infinitos primos em a mod m se mdc(a, m) = 1; π(x; m, a) ~ π(x)/φ(m) | Teorema | Frequência por classe contra 1/φ(m) |
| Viés de Chebyshev: mais primos ≡ 3 do que ≡ 1 (mod 4) em boa parte dos intervalos | Observação empírica | Contagem por classe |
| Nenhum polinômio não constante assume apenas valores primos | Teorema | (justifica o texto sobre Ulam) |
| Diagonais de Ulam e curvas de Sacks (1994) correspondem a polinômios quadráticos com densidade alta de primos | Observação empírica; explicação parcial pela conjectura de Bateman–Horn (1962) | Densidade por diagonal contra 1/ln n |
| Primos em [x, x + h] seguem aproximadamente uma Poisson de média h/ln x | Conjectura (Gallagher, 1976, sob Hardy–Littlewood), só para h da ordem de ln x | Teste de aderência com h limitado |

Nomes e anos acima devem ser conferidos nas fontes antes de entrarem no relatório.

## 4. Entradas

Parâmetros do protótipo, lidos de `config/default.yaml` (outro arquivo pode ser indicado com
`--config` em `python -m primos_prob`):

| Parâmetro | Tipo | Domínio | Padrão |
|---|---|---|---|
| `population.lower` | inteiro | entre 0 e `upper` | 0 |
| `population.upper` | inteiro | maior ou igual a `lower` | 100 |
| `experiment.n_draws` | inteiro | 1 a tamanho da população | 10 |
| `experiment.n_simulations` | inteiro | maior ou igual a 1 | 100000 |
| `experiment.seed` | inteiro | maior ou igual a 0 | 42 |

Contagem (`config/counting.yaml`): `n_max` e `n_points`. Estrutura (`config/structure.yaml`):
`n_max` e `n_walk_points`. Os módulos dos resíduos (3, 4, 8 e 10) estão fixos no código. O tamanho h
de intervalo (aderência à Poisson) não foi implementado.

## 5. Processamento

1. Gerar o espaço amostral e os primos (divisão de tentativa no protótipo; crivo de
   Eratóstenes nas etapas seguintes).
2. Calcular o modelo teórico (hipergeométrica, binomial, aproximações assintóticas).
3. Simular por Monte Carlo, com gerador aleatório recebido como argumento.
4. Comparar teoria e simulação com tolerância estatística (erro padrão e teste de aderência).
5. Produzir tabelas e figuras.
6. Gravar o manifesto da execução.

## 6. Saídas

- Tabelas em CSV, uma por teoria, com colunas: grandeza, valor teórico, valor observado,
  erro, status (teorema, conjectura, observação empírica).
- Figuras (PDF ou SVG, e PNG) com eixos rotulados e com unidades, título, legenda,
  legenda explicativa (caption), escala logarítmica quando fizer sentido, paleta acessível
  e convenção única de separador decimal.
- `manifest.yaml` por execução: parâmetros, semente, versões das bibliotecas, *commit* do
  código e lista de arquivos gerados.
- Relatório em `docs/` com a teoria necessária, os dados finais e a comparação com a teoria.

## 7. Contratos dos componentes

O projeto aplica "programação por contrato": cada componente declara pré-condições,
pós-condições e invariantes, que são validados no código (exceções claras) e cobertos por
testes. Contratos de componentes de interface (props, eventos, *slots*) não se aplicam,
porque o projeto não tem interface gráfica; a API pública é o conjunto de funções abaixo e
os argumentos da linha de comando (`python -m primos_prob`). Os módulos de contagem, estrutura e
CLI seguem os mesmos contratos, descritos nas *docstrings* de cada função.

**`primes.is_prime(n)`**
- Pré-condição: `n` é `int` (não `bool`).
- Pós-condição: devolve `True` se e somente se `n >= 2` e não há divisor em `2..⌊√n⌋`.
- Invariante: função pura (sem estado global).
- Erros: `TypeError` se `n` não for `int`.

**`primes.primes_up_to(n)`**
- Pré-condição: `n` é `int` (não `bool`) e `n >= 0`.
- Pós-condição: array de inteiros estritamente crescente com todos os primos `<= n` e
  nenhum composto; seu tamanho é π(n).
- Invariante: função pura.
- Erros: `TypeError` se `n` não for `int`; `ValueError` se `n < 0`.

**`theory.hypergeom_pmf(k, N, K, n)`**
- Pré-condição: inteiros com `0 <= K <= N`, `0 <= n <= N` e `0 <= k <= n`.
- Pós-condição: devolve uma probabilidade em [0, 1]; vale 0 fora do suporte; a soma sobre
  `k` é 1.
- Invariante: função pura.
- Erros: `ValueError` se as pré-condições falharem.

**`simulation.simulate_prime_counts(population, primes, n_draws, n_sims, rng)`**
- Pré-condição: `rng` é `numpy.random.Generator`; `1 <= n_draws <= len(population)`;
  `n_sims >= 1`; os primos pertencem à população.
- Pós-condição: array com `n_sims` inteiros em [0, `n_draws`]; mesma semente, mesma saída.
- Invariante: não altera `population` nem `primes`.
- Erros: `TypeError` e `ValueError` conforme a pré-condição violada.

**`plotting.*`**
- Pré-condição: dados prontos (arrays não vazios, finitos e de mesmo comprimento).
- Pós-condição: devolve `(fig, ax)`, sem exibir nem salvar.
- Erros: `ValueError` para dados vazios ou de formatos incompatíveis.

## 8. Casos de erro

| Situação | Comportamento |
|---|---|
| Arquivo de configuração ausente ou inválido | `ValueError` com a chave problemática |
| `n_draws` maior que o tamanho da população | `ValueError` |
| Semente ou contagens com tipo errado | `TypeError` |
| Limite superior de primos acima do máximo documentado | `ValueError` explicando o limite de memória |
| Pasta de saída sem permissão de escrita | `OSError` (propagado, com mensagem) |
| Contagens do protótipo diferentes da referência | Teste de regressão falha |

## 9. Critérios de aceite

| Nº | Critério |
|---|---|
| A1 | `pytest` passa e `ruff check` não aponta avisos |
| A2 | A refatoração reproduz `tests/reference/prototipo_01.json` (contagens idênticas) |
| A3 | π(10^k) confere nos testes para k = 2..7: 25; 168; 1229; 9592; 78498; 664579. Para k = 8 (5761455) o crivo do projeto dá o mesmo valor, conferido em execução avulsa, fora dos testes |
| A4 | Hipergeométrica: soma = 1, média e variância conferidas; Monte Carlo dentro de tolerância estatística justificada no teste |
| A5 | P_N contra 1/ln N e Li(x): erro relativo reportado em tabela (o critério é reportar, não ajustar) |
| A6 | Cada figura tem eixos rotulados, legenda, caption e tabela correspondente |
| A7 | Toda afirmação teórica tem rótulo (teorema, conjectura, heurística ou empírica) e fonte |
| A8 | Em um clone novo, instalar e rodar um único comando regenera resultados idênticos e o manifesto |
| A9 | README, esta spec, `docs/ai_usage.md` e `docs/etica_e_seguranca.md` presentes |

## 10. Fora do escopo

Demonstrar o Teorema dos Números Primos ou a Hipótese de Riemann; aprendizado de máquina;
interface gráfica; criptografia; afirmar resultados novos de teoria dos números.

## 11. Limitações conhecidas

O modelo de Cramér é heurístico e falha em detalhes (paridade, primos gêmeos). Conjecturas
são observadas, nunca afirmadas. O Monte Carlo tem erro de ordem 1/√M. O crivo é limitado
pela memória disponível.

## 12. Contratos da refatoração incremental

| Responsabilidade | Pré-condição | Pós-condição e invariantes |
|---|---|---|
| Configuração | Campos inteiros, sem booleanos, nos domínios declarados. YAML com as seções e campos obrigatórios. | A construção direta e o carregamento aplicam o mesmo contrato. Inteiros NumPy mantêm o valor e são armazenados como `int` para serialização. Configurações permanecem imutáveis. |
| Aproximações | Escalares ou vetores reais finitos no domínio de cada fórmula. | Formato preservado, cálculo em `float64` e entradas intactas. Texto, booleanos e complexos causam `TypeError`. Valores não representáveis ou fora do domínio causam `ValueError`. |
| Amostragem | População unidimensional de inteiros distintos, conjunto de primos fornecido como subconjunto e `Generator` explícito. | Métodos preservam tipos e formas de saída. Nenhum dado de entrada é modificado e argumentos inválidos são rejeitados antes de consumir o gerador. O laço histórico mantém a sequência de referência. |
| Análise de trajetórias | Matriz de probabilidades e parâmetros populacionais válidos. Contagens recuperadas da última rodada dentro do suporte hipergeométrico. | A análise prepara médias, quantis, limites e frequências. A renderização consome esses dados, retorna a figura e seus eixos e não executa simulação. |
| Artefatos | Caminho de configuração existente antes da execução e diretório de saída gravável. | Nomes, esquema CSV e formato de manifesto preservados. Figuras pertencentes à execução são fechadas também em falhas de gravação. |
| Regressão | Configurações padrão, dependências fixadas e referência histórica do protótipo. | Os três CSVs devem ser idênticos byte a byte e os hashes do manifesto devem descrever os arquivos gerados. |

A comparação com a cota de Schoenfeld no gráfico usa a integral deslocada do projeto e é uma
**OBSERVAÇÃO EMPÍRICA** nos pontos avaliados. O **TEOREMA** condicional à hipótese de Riemann
usa a integral logarítmica convencional. A diferença de normalização é a constante `li(2)`.
