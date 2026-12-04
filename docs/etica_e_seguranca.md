# Aspectos éticos e de segurança

## Dados e privacidade

- Os dados do projeto são apenas números inteiros e primos gerados por código. Não há dados
  pessoais, sensíveis ou confidenciais; a LGPD não se aplica ao conteúdo. Mesmo assim, não
  entram dados pessoais no repositório nem em prompts.
- Nenhuma chave, token ou senha vai para o repositório. `.env` e `.vscode/` ficam fora do
  Git (`.gitignore`). A autenticação com o GitHub usa chave SSH, e a chave privada nunca é
  versionada.

## Transparência sobre o uso de IA

Todo uso de IA é registrado em `docs/ai_usage.md`, incluindo os erros encontrados. A IA é
ferramenta de desenvolvimento e não é componente da solução.

## Validação e verificação

Código gerado por IA só entra depois de executado e verificado (testes, referência
numérica, valores conhecidos e revisão do autor). Os limites dessa verificação, incluindo os
valores de referência que não foram conferidos em tabelas independentes, estão declarados em
`docs/ai_usage.md`.

## Honestidade científica

- Cada afirmação teórica é rotulada como teorema, conjectura, heurística ou observação
  empírica, com a fonte clássica indicada (autor e ano), a ser conferida pelo leitor.
- Conjecturas e modelos heurísticos são comparados com os dados, mas nunca apresentados
  como fatos. Discrepâncias são reportadas.
- O projeto não propõe resultados novos de teoria dos números.

## Reprodutibilidade

Versões fixadas, semente registrada, configuração em arquivo e manifesto por execução
permitem que qualquer pessoa repita os resultados.

## Licença e autoria

O código é distribuído sob a licença MIT (ver `LICENSE`).
