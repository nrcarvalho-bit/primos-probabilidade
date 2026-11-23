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
