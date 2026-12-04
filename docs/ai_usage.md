# Uso de IA no projeto

## Resumo

- IA como **ferramenta de desenvolvimento**: sim.
- IA como **componente da solução**: não. Nenhum modelo de linguagem ou de aprendizado de
  máquina é chamado pelo código, e nenhum modelo foi treinado. Por isso não há base de
  treino, hiperparâmetros nem particionamento treino/validação/teste a reportar. O Monte
  Carlo é simulação estatística, não aprendizado de máquina.

## Como a IA foi usada

| Data | Ferramenta | Uso | Verificação |
|---|---|---|---|
| 22/11/2026 | Claude (chat) | Explicação de boas práticas de código científico, plano de refatoração, revisão da teoria dos números e scripts auxiliares (`scripts/make_reference.py` e scripts temporários de criação de arquivos, já removidos) | Scripts executados pelo autor; contagens do Monte Carlo conferidas contra o notebook original (idênticas); `git status` conferido antes de cada commit |
| 22/11/2026 | Cline com modelo Gemini | Análise do repositório e plano do Passo 1; executou parte dele (`.gitignore`, configuração local do editor, movimentação da figura) até a cota gratuita acabar | Arquivos conferidos pelo autor (`cat`, `git status`, `git check-ignore`); commits feitos manualmente pelo autor |

> Atualize esta tabela a cada passo em que a IA for usada.

## Erros da IA encontrados e corrigidos

1. Um plano do agente usava o caminho de uma pasta que já não existia; a tarefa foi
   recomeçada na pasta correta.
2. O relatório de um agente apontou a probabilidade P(X = 10) como cerca de 1,76e-7; o
   cálculo exato dá cerca de 1,70e-7 (conferido por código).
3. Um plano de agente propunha adicionar uma dependência (`scipy`) antes de ela ser usada;
   a regra do projeto é adicionar dependências só com uso e justificativa.
4. Uma orientação omitiu que o ambiente virtual precisa ser recriado depois de renomear a
   pasta do projeto; o problema foi corrigido.

## Limites da automação

- Agentes trabalham primeiro em modo de planejamento e só executam depois da aprovação do
  autor; comandos são aprovados um a um.
- Commits e tags são feitos pelo autor.
- O `AGENTS.md` define o escopo, as proibições e as regras de proteção de dados.

## Verificação do código gerado por IA

- Referência numérica do protótipo (`tests/reference/`), gerada e conferida contra o
  notebook original.
- Testes automáticos (`pytest`) e análise estática (`ruff`).
- Valores conhecidos de π(10^k) e propriedades matemáticas (soma das probabilidades,
  média e variância).
- Revisão humana de cada mudança antes do commit.
- Nenhuma afirmação teórica entra sem rótulo e fonte (ver a especificação do projeto).

## Registro de verificação e erros (passos 4 a 7)

### Como o trabalho foi dividido

- **Claude (assistente):** escreveu código, testes e scripts, e os executou em ambiente isolado antes de
  entregar. Explicou cada passo.
- **Nicolas (autor):** colou e executou os comandos no próprio terminal (WSL e VS Code), conferiu as
  saídas, fez **todos** os commits e tomou as decisões de escopo: trilha de pesquisa, sequência de
  gráficos, documentação em português, Python, notebook commitado com saídas.
- **Cline (Gemini, plano gratuito):** usado apenas em edições que dependem de ler o repositório. O plano
  era revisado antes de executar ("Act").
- Nenhum agente fez commit, push ou tag.

### Erros encontrados e correções

| Origem | O que aconteceu | Como foi detectado | Correção |
|---|---|---|---|
| Cline | O plano usava `from primos_prob import (...)`, o que daria `ImportError` | Revisão do plano antes do "Act" | Imports dos submódulos (`from primos_prob.theory import ...`) |
| Cline | Heurística em `plotting.py` (multiplicar por 100 se o máximo fosse <= 1) | Revisão do código | Contrato estrito: entradas em fração [0, 1], com validação |
| Cline | Erros de estilo (UP035, E501) | `ruff check` | Correção por `sed` |
| Cline | Em um passo, a alteração foi validada apenas em um processo isolado | Revisão do resultado | `pytest`, `ruff` e reexecução do notebook feitos no ambiente real |
| Código gerado | `plot_pmf_comparison` não validava `expected_value` | Teste escrito pelo assistente falhou | Validação acrescentada |
| Assistente | Teste importava `hypergeom_variance` de `theory` (está em `stats`) | Falha ao rodar os testes | Import corrigido |
| Assistente | Célula do notebook passava `numpy.int64` a uma função com contrato estrito | `TypeError` ao executar o notebook | `int(r)` na célula; depois, o contrato passou a aceitar inteiros do NumPy |
| Assistente | Teste esperava 12 primos em 10..60 (são 13) | Falha ao rodar os testes | Valor corrigido |
| Fluxo | Scripts alteravam o `.ipynb` com a aba aberta (versão antiga na memória), duas vezes | Seções novas não apareciam | Fechar ou reverter a aba antes, depois "Restart" e "Run All" |
| Fluxo | `NameError` por kernel desatualizado | Execução do notebook | "Restart" e "Run All" |
| Fluxo | Comandos de shell colados dentro de um arquivo `.py`; colagem de 335 linhas truncada | `SyntaxError`; arquivo incompleto | Arquivos divididos em partes de até cerca de 240 linhas |
| Revisão do autor | Primeiro gráfico de trajetórias era matematicamente correto, mas ilegível (formava uma "rede") | O autor apontou a aparência | Redesenho: faixas de variação, lei exata de $p_r$ e cinco verificações de coerência |

### Decisões de projeto

- **Laço de referência:** vetorizar muda a sequência do gerador aleatório. O laço do protótipo continua
  sendo a referência (testes exigem as mesmas contagens); as versões rápidas são validadas por
  qui-quadrado contra a hipergeométrica, e não por igualdade.
- **Contratos estritos:** erros explícitos (`TypeError`, `ValueError`), sem correção silenciosa. Inteiros
  do NumPy (`numpy.int64`) eram recusados no início; o contrato passou a aceitá-los
  (convertidos para `int`), mantendo a recusa de `bool` e `float`.
- **Honestidade científica:** toda afirmação é classificada como TEOREMA, CONJECTURA, heurística ou
  OBSERVAÇÃO EMPÍRICA; nenhum dado ou equação foi inventado.

### O que foi verificado (evidências)

- **Fidelidade ao protótipo:** teste de regressão com 100 000 simulações reproduz as contagens do
  notebook original exatamente.
- **Teoria contra simulação:** qui-quadrado 4,689 (8 graus de liberdade, p = 0,7902); média 2,4752
  (teórica) contra 2,4822 (simulada).
- **Poder do teste:** um modelo errado (binomial) é rejeitado com p < 1e-6.
- **Permutabilidade:** $E[p_r] = K/N$ confere com a lei exata (tolerância 1e-12) e com 20 000 trajetórias
  (maior |z| = 0,96; razão de variâncias 0,997; qui-quadrado p = 0,8465).
- **Contratos:** 287 testes automatizados, com casos inválidos parametrizados.
- **Reprodutibilidade:** a tabela CSV tem o mesmo SHA-256 em dois ambientes diferentes (Python 3.13 e
  3.14.4, NumPy 2.5.3 e 2.5.5); o `manifest.yaml` registra commit, `dirty` e hashes.
- **Desempenho (WSL2, 100 000 simulações):** laço 6,9 s; vetorizada 0,24 s; direta 0,010 s.

### Limites desta verificação

- Os critérios estatísticos usam limiares de tolerância; simulação não prova a teoria.
- Só Python 3.14.4 foi testado (o `pyproject.toml` declara 3.10 ou superior).
- A calibração dos p-valores das simulações rápidas sobre 300 sementes foi feita pelo assistente em
  ambiente isolado e **não** está no repositório como teste.
- O autor deve conferir este registro contra o histórico de commits antes da entrega.

## Registro de verificação e erros (passos 8 a 10)

### O que foi verificado

- **Contagem de primos.** π(10^k) para k = 1 a 7 foi comparado com os valores clássicos
  (4, 25, 168, 1 229, 9 592, 78 498, 664 579). Li(x) foi comparada com a integração numérica
  de `scipy.integrate.quad`. As propriedades "Li(x) > π(x)" e "|Li − π| < √x ln x / (8π)" foram
  testadas em 2 657 ≤ x ≤ 10^7 e rotuladas como **observação empírica**; a cota só vale sob a
  hipótese de Riemann.
- **Lacunas e resíduos.** As 22 lacunas recordes até 10^7, os pares de primos gêmeos até 10^k, a
  contagem mod 4 em 10^6 e a primeira inversão de Chebyshev (26 861) foram reproduzidos por
  cálculo e conferidos com listas clássicas. **Esses valores de referência foram escritos pela
  IA de memória e só então confirmados pelo cálculo; não foram conferidos de forma independente
  em uma tabela publicada (por exemplo, OEIS).** Essa conferência fica a cargo do autor.
- Cada módulo novo foi escrito e testado pela IA antes de entregar os comandos; o autor rodou
  `pytest` e `ruff` e a saída bateu com a esperada (476 testes ao final).

### Erros encontrados e como foram tratados

- A IA escreveu "erro relativo de cerca de 11 % em 10^7" para x/ln x; o cálculo deu 6,6 %
  (e π/(x/ln x) = 1,07). O texto foi corrigido antes de ir ao repositório.
- Dois testes iniciais eram estritos demais (Li com erro 10 vezes menor em 10^3 e densidade a 10 %
  de 1/ln x em 10^4). Foram **ajustados ao que os dados mostram** (2 vezes e 15 %), declarando o
  motivo, e não relaxados em silêncio.
- A figura exigia x ≥ 2 657 (cota de Schoenfeld), mas a configuração aceitava n_max menor; o
  contrato da configuração foi corrigido e testado.
- Hipótese descartada: comparar lacunas normalizadas com a exponencial por distância de
  Kolmogorov-Smirnov (0,13). Como as lacunas são inteiros pares e dependentes, a distância
  engana; ficou o desvio-padrão (0,83 contra 1) como observação.
- Erros de processo: a IA enviou o bloco da parte 1 com a contagem de linhas errada (217 em vez
  de 218) e mencionou "comandos da mensagem anterior" que ainda não tinha enviado; blocos foram
  colados incompletos e o `pytest` acusou os módulos ausentes (corrigido ao colar o resto); um
  `git commit -am` incluiu um arquivo a mais do que o título dizia (commit ac9c784).

### Limites

- Nenhum resultado vale além de 10^7. Nada aqui demonstra as conjecturas citadas.
- Os p-valores do protótipo usam uma única semente (42).

## Registro de verificação e erros (passo 11: CLI e integração contínua)

- **O que foi feito.** `python -m primos_prob` (subcomandos `prototype`, `counting`, `structure` e `all`)
  e o fluxo `.github/workflows/ci.yml` (ruff e pytest). A IA escreveu e testou o CLI antes de entregar
  os comandos; o autor rodou `ruff` e `pytest` e obteve 482 testes passando.
- **Erro de planejamento da IA.** A primeira versão do CI usava Python 3.11 e 3.13, mas o
  `requirements.txt` fixa versões instaladas em Python 3.14 e não há como saber, sem rodar, se
  elas instalam no 3.11. A matriz foi trocada para 3.13 e 3.14 antes do primeiro push.
- **Limite do ambiente da IA.** O teste que roda `python -m primos_prob` em subprocesso falhou no
  ambiente da IA porque o pacote não estava instalado; ele passa no ambiente do autor, onde o
  pacote está instalado em modo editável.
- **Verificado no GitHub (03/12/2026).** A primeira execução do CI (commit 32f5cb3) passou nos dois
  jobs (Python 3.13 e 3.14), em 1 min 27 s. Houve dois avisos de depreciação do Node 20 nas
  ações `checkout@v4` e `setup-python@v5`; não são falhas.

### Refatoração incremental dos contratos e da execução

Com autorização do autor, o agente adicionou primeiro testes que reproduziam falhas de validação,
precisão e fechamento de figuras. A implementação centralizou os contratos comuns, separou a análise
de trajetórias da renderização e reuniu a leitura YAML e a gravação de artefatos. Também foram revisados
os rótulos e as hipóteses da comparação empírica com a cota de Schoenfeld. A regressão do notebook
original e as tabelas versionadas serviram como referências. As conferências locais usam
`pytest -q`, `ruff check .` e `ruff format --check src scripts tests`.
