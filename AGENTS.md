PROJETO: probabilidade de números primos em Python. Protótipo: notebook
01_primes_probability.ipynb (primos em {0..100}, sem reposição; hipergeométrica vs
Monte Carlo, 100.000 simulações, seed 42). Meta: biblioteca pequena e instalável +
notebooks de estudo, publicada no GitHub e funcional para qualquer pessoa.

EXPANSÃO: "infinitos primos" NÃO é sortear uniformemente em N (isso não existe).
Estudamos o limite N -> infinito: densidade pi(N)/N ~ 1/ln N (Teorema dos Números
Primos), hipergeométrica -> binomial, modelo de Cramér, lacunas entre primos.

DECISÕES (edite se quiser): nome do repositório primos-probabilidade; pacote
primos_prob em src/ (src layout, pip install -e .); identificadores em inglês;
README e docstrings em inglês e português; licença MIT (confirmar comigo).

ARQUITETURA: dependências em uma direção (cli/scripts/notebooks -> simulation, theory,
plotting -> primes). Núcleo puro (sem I/O, print, estado global). Aleatoriedade
injetada (funções recebem rng: np.random.Generator). Resultados em dataclasses.
I/O só nas bordas. Validar parâmetros com erro claro (nunca "clamp" silencioso).
Parâmetros em config/default.yaml. pathlib e caminhos relativos. logging, não print.

PROCESSO: um passo = uma ou poucas mudanças = commit pequeno com mensagem explicando o
porquê. Refatorar NÃO muda resultado. Nunca misturar refatoração com mudança
científica. Antes de alterar arquivos, apresente o plano e espere aprovação. Ao final,
explique o que mudou, por quê, como verificou e que boa prática foi aplicada.

TEORIA: nível essencial no projeto; cada afirmação rotulada TEOREMA, CONJECTURA ou
OBSERVAÇÃO EMPÍRICA, com referência e verificação numérica. Não invente resultados
nem números. Linguagem cuidadosa ("consistente com", não "provou").

NÃO FAZER: apagar arquivos sem pedir; adicionar dependências sem justificar; afirmar
que funciona sem ter rodado os testes; executar mais que o passo pedido.