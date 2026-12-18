# Como funciona a IA moderna (LLMs): um guia introdutório

*Para leitores curiosos de qualquer área, com detalhe extra para programadores.*

> **Tradução do inglês.** Este documento foi traduzido da versão original em inglês de 18 de dezembro de 2026.
> A versão em inglês é a de referência e é atualizada primeiro: <https://github.com/JorgeValente/ai-primer>.
> Em caso de dúvida ou diferença, prevalece o texto em inglês.

> **Como ler.** O texto não simplifica, mas ajuda: as caixas 💡 explicam termos técnicos, e cada exemplo de código
> está marcado **Para programadores** e é seguido de uma caixa 📖 com a mesma ideia em palavras simples. Pode saltar o código à vontade.
>
> **Duas partes.** A Parte A (secções 1 a 8) explica como a tecnologia funciona e muda devagar.
> A Parte B (secção 9) é um retrato datado do mercado e desatualiza-se em poucos meses.
>
> **Retrato do mercado atualizado pela última vez: 6 de dezembro de 2026.**

---

## Índice

**[Resumo curto da IA e porque não é inteligente](#resumo-curto-da-ia-e-porque-não-é-inteligente)**

1. [A versão curta](#1-a-versão-curta) (inclui uma breve história, do Prolog ao ChatGPT)
2. [Tokens: o que o modelo realmente vê](#2-tokens-o-que-o-modelo-realmente-vê)
3. [O transformer](#3-o-transformer)
4. [Treino: como se faz um modelo](#4-treino-como-se-faz-um-modelo)
5. [Inferência: como um modelo responde](#5-inferência-como-um-modelo-responde)
6. [Parâmetros: o que significa realmente 8B vs 52B](#6-parâmetros-o-que-significa-realmente-8b-vs-52b) (inclui 6.6, um bom PC doméstico por ano, de 2018 a 2026)
7. [Mistura de Especialistas (MoE)](#7-mistura-de-especialistas-moe)
8. [Limites, modos de falha e a questão da segurança](#8-limites-modos-de-falha-e-a-questão-da-segurança)
9. [Retrato do mercado (dezembro de 2026)](#9-retrato-do-mercado-dezembro-de-2026)
10. [Glossário](#10-glossário)
11. [Para ler mais: pessoas, artigos, podcasts e livros](#11-para-ler-mais-pessoas-artigos-podcasts-e-livros)
12. [Atualizações](#12-atualizações)
13. [Créditos](#13-créditos)

---

## Resumo curto da IA e porque não é inteligente

Os assistentes de conversação de IA atuais, como o ChatGPT, o Claude e o Gemini, assentam em **Grandes Modelos de
Linguagem** (LLMs, do inglês *Large Language Models*): programas treinados com grande parte de tudo o que a humanidade
escreveu, para fazer uma coisa extremamente bem, que é prever o próximo pedaço de texto. Um treino adicional ensina-os
a seguir pedidos, a ser úteis e a resolver problemas passo a passo. O resultado consegue escrever, resumir, traduzir,
explicar, programar e argumentar, muitas vezes melhor do que a maioria das pessoas, e melhora de poucos em poucos meses.

*Parece* inteligente porque a escrita humana está cheia de inteligência: explicações, argumentos, soluções e código.
Um modelo que absorveu biliões de palavras dessa escrita consegue recombinar esses padrões para responder a perguntas
que nunca viu. Mas, no sentido comum da palavra, **não é inteligente**:

- **Aprendeu sobre o mundo apenas através de texto.** Leu descrições das coisas, não as conheceu. A sua noção do que
  é verdade é uma noção do que é *provável que esteja escrito*.
- **Não tem noção de verdade.** Não consegue distinguir o que sabe do que inventa, por isso pode afirmar coisas
  falsas com total confiança ("alucinação").
- **Não aprende com a experiência.** O seu conhecimento fica congelado quando o treino termina. Cada conversa começa
  do zero, e as funções de "memória" são notas coladas de volta na conversa.
- **Não tem objetivos nem desejos próprios.** Não faz nada até lhe pedirem. Quando um "agente" de IA persegue um
  objetivo, foi uma pessoa que lho deu.
- **As suas capacidades são desiguais de uma forma pouco humana.** Pode redigir um contrato jurídico e a seguir
  contar mal as letras de uma palavra, ou falhar um quebra-cabeças simples formulado de forma pouco habitual.
- **O seu "pensamento" é mais do mesmo.** O raciocínio passo a passo de um modelo de raciocínio também é texto
  gerado. Ajuda muito, mas não é uma mente separada a verificar o trabalho.

Uma ressalva justa: não existe uma definição consensual de inteligência, os especialistas discordam sobre quanto
estes sistemas "compreendem", e a fronteira continua a mover-se à medida que as capacidades crescem. A forma mais
segura de ver a IA atual é como uma máquina de padrões extraordinariamente capaz: **hábil, mas não sábia**. Use-a como
uma ferramenta poderosa e verifique o seu trabalho em tudo o que for importante. O resto deste documento explica como
funciona e porque se comporta assim.

---

## 1. A versão curta

> 💡 **Em palavras simples.** Um **LLM** (Grande Modelo de Linguagem) é o motor dentro do ChatGPT, do Claude (incluindo o Claude Code) e do Google Gemini. A aplicação é o carro; o LLM é o motor. "Grande" refere-se ao tamanho: milhares de milhões de números internos aprendidos a partir de texto.

### A pirâmide da IA num relance

```text
         .       \      |      /       .
           .      \     |     /      .
             .     \    |    /     .
               .    \   |   /    .
                 .   \  |  /   .
                   .  \ ' /  .
                       / \
  - - - - - - -       /   \       - - - - - - -
      .  .  .        /  👁 \        .  .  .
                    /_______\


                /   A definir   \                   § ?   a próxima camada: ainda desconhecida
               /_ _ _ _ _ _ _ _ _\
              _ __ _ ___ _ __ _ __
             /   Apps e agentes    \                §5    apps de conversa, código, agentes
            /_______________________\
           /     Raciocínio (RL)     \              §4.5  modelos que "pensam"
          /___________________________\
         /   Ajuste de preferências    \            §4.4  RLHF: útil, honesto, seguro
        /_______________________________\
       /      Ajuste por instruções      \          §4.3  SFT: segue pedidos
      /___________________________________\
     /             Pré-treino              \        §4.1  o modelo base: prever o próximo token
    /_______________________________________\
   /          Transformer + tokens           \      §2-3  a arquitetura
  /___________________________________________\
 /                Dados + GPUs                 \    §4.1  biliões de palavras, enorme computação
/_______________________________________________\
```

Leia-a de baixo para cima. Cada camada assenta na de baixo, e os números de secção indicam onde é explicada. Tal como a pirâmide inacabada da nota de um dólar americano, o topo não está terminado:

- **O olho** está no cume luminoso, como na nota de um dólar. É a única parte que a maioria das pessoas vê: a aplicação de conversa ou o assistente (ChatGPT, Claude, Gemini).
- **A pirâmide em baixo** está inacabada (o bordo superior é irregular): cada ano acrescenta uma nova camada (raciocínio em 2024 a 2025, agentes em 2025 a 2026).
- **"A definir"** é uma camada provisória (base tracejada) entre a pirâmide e o cume: o próximo grande avanço, que ninguém sabe ainda nomear. O espaço à volta é a parte que ainda falta.

Um **Grande Modelo de Linguagem (LLM)** é uma função muito grande que recebe um pedaço de texto e devolve uma
probabilidade para cada possível pedaço de texto seguinte. No essencial, é só isto que faz:

**Para programadores:**

```
f(previous text) -> probability distribution over the next token
```

> 📖 **A mesma ideia, sem código.** Imagine o corretor automático mais lido do mundo. Escreve "A capital de França é", e ele ordena todos os possíveis pedaços de palavra seguintes: "Paris" 92%, "uma" 3%, e assim por diante. Escolhe um, acrescenta-o ao texto e volta a perguntar a si próprio. Um ensaio inteiro é escrito desta forma, um pedaço de palavra de cada vez.

Para escrever uma resposta completa, chama-se a função num ciclo: escolher o próximo token da distribuição,
acrescentá-lo, chamar de novo. Tudo o resto que as pessoas veem, como conversa, programação, raciocínio e uso de
ferramentas, é construído sobre esse ciclo.

O que o torna "grande" é o número de **parâmetros**: os números (pesos) dentro da função que foram ajustados
durante o treino. Um modelo "8B" tem cerca de 8 mil milhões deles, e um modelo "52B" tem cerca de 52 mil milhões.
Mais parâmetros significam mais capacidade para guardar conhecimento e padrões. Também exigem mais memória e
computação, e custa mais pô-lo a funcionar.

Ninguém escreve as regras dentro de um LLM. O seu comportamento vem do treino com biliões de palavras de texto e de
um refinamento posterior com exemplos e avaliações. É por isso que pode ser muito capaz e ainda assim cometer erros
com confiança. Aprendeu como é um texto plausível, não uma base de dados de factos verificados.

O resto deste documento desenvolve cada uma destas frases.

### 1.1 Em que difere da IA mais antiga (uma história muito curta)

> 💡 **Em palavras simples.** **IA** é todo o campo de pôr computadores a fazer coisas que parecem inteligentes. **Aprendizagem automática** (*machine learning*) é a parte em que o computador aprende com exemplos em vez de seguir regras escritas por uma pessoa. Os LLMs são um tipo de aprendizagem automática.

| Quando | Abordagem | Exemplos | Como funcionava |
|---|---|---|---|
| 1956 a anos 80 | **IA simbólica**, a "boa e velha IA" | LISP, **Prolog** (1972), sistemas periciais como o MYCIN (medicina) e o XCON (configuração de computadores) | Pessoas escreviam factos e regras (`parent(X,Y) :- ...`). Um motor lógico procurava demonstrações. |
| Final dos anos 80 a anos 90 | "Invernos da IA" e métodos estatísticos | Filtros de spam bayesianos, árvores de decisão, Deep Blue (xadrez, 1997) | Os sistemas de regras eram demasiado frágeis e caros de manter, por isso o campo passou a aprender probabilidades a partir de dados. |
| Anos 2000 | Aprendizagem automática clássica | SVMs, florestas aleatórias, tradução automática estatística | Pessoas desenhavam as *características*, e o computador aprendia os pesos. |
| 2012 a 2017 | **Aprendizagem profunda** (*deep learning*) | AlexNet (imagens, 2012), word2vec, AlphaGo (2016) | As redes neuronais passaram a aprender também as características. As GPUs e os grandes conjuntos de dados tornaram-nas práticas. |
| 2017 a 2020 | **Transformers** e pré-treino | "Attention Is All You Need" (2017), BERT, GPT-2, GPT-3 (2020, 175B) | Uma só arquitetura, treinada com enormes quantidades de texto para prever o próximo token. A escala revelou-se o fator mais importante. |
| Nov. 2022 em diante | **Assistentes de conversa** | ChatGPT, depois Claude, Gemini e modelos abertos | Os mesmos modelos, mais ajuste por instruções e RLHF para seguirem pedidos (secção 4). Desde 2024, RL para raciocínio e agentes. |

**O que mudou, e porque venceu a nova abordagem**

- **Regras escritas por pessoas vs padrões aprendidos com dados.** Em Prolog codifica-se o conhecimento de forma
  explícita, e o sistema raciocina corretamente *dentro* desse conhecimento. Um LLM nunca recebe regras. Absorve
  padrões estatisticamente a partir de biliões de palavras. Ninguém teve de escrever as regras da gramática, do estilo
  de programação ou da medicina.
- **Frágil vs flexível.** Os sistemas periciais falhavam fora do seu domínio estreito e perante qualquer entrada que os
  autores não tivessem previsto (gralhas, frases invulgares). Os LLMs lidam com linguagem aberta e desarrumada em
  qualquer domínio.
- **Exato vs aproximado.** É este o compromisso. Uma resposta do Prolog é uma demonstração: determinística,
  explicável e certa ou "não". Uma resposta de um LLM é uma continuação provável. Pode estar errada e soar confiante,
  e não é possível rastrear exatamente porque disse o que disse.
- **O que tornou a mudança possível:** a internet (dados), as GPUs (computação paralela barata) e o transformer (uma
  arquitetura que continua a melhorar à medida que ambos crescem). A velha ideia das regras não morreu. Os sistemas
  modernos combinam muitas vezes um LLM com ferramentas exatas, como execução de código, bases de dados, calculadoras
  ou *solvers*, juntando as duas abordagens.

---

## 2. Tokens: o que o modelo realmente vê

> 💡 **Em palavras simples.** Um **token** é a unidade de medida do texto em IA, como o byte para o armazenamento ou o kWh para a eletricidade. Corresponde mais ou menos a uma palavra ou a um pedaço de palavra (cerca de 4 letras em inglês). Preços, limites e velocidade são todos contados em tokens, e imagens ou áudio também são convertidos em tokens.

O modelo não vê caracteres nem palavras. Vê **tokens**: identificadores inteiros de um vocabulário fixo
(normalmente 100 mil a 260 mil entradas) produzidos por um *tokenizer*, em geral uma variante de **Byte-Pair Encoding (BPE)**.

- O BPE parte de bytes e junta repetidamente os pares adjacentes mais frequentes num corpus de treino. Palavras
  comuns tornam-se um só token (`" security"`), e palavras raras dividem-se em pedaços (`" Coutinho"` -> `" Cout" "inho"`).
- Regra prática para o inglês: **1 token ≈ 0,75 palavras ≈ 4 caracteres**. Código, português e chinês costumam
  gastar mais tokens por palavra, por isso o mesmo conteúdo custa mais.
- Todos os limites e preços são em tokens: a **janela de contexto** (quantos tokens o modelo consegue considerar de
  uma vez, hoje entre 128 mil e mais de 1 milhão), os preços das APIs (por milhão de tokens, com entrada e saída
  cobradas em separado) e a velocidade (tokens por segundo).

Efeitos secundários que vale a pena conhecer:

- Tarefas ao nível do carácter (contar letras, inverter palavras, aritmética exata com números longos) são
  difíceis, porque o modelo nunca vê os caracteres diretamente.
- Cada identificador de token corresponde a um vetor (um ***embedding***, por exemplo 4096 números decimais). A partir
  daí, o modelo só faz álgebra linear com vetores.

---

## 3. O transformer

> 💡 **Em palavras simples.** Uma **rede neuronal** é uma enorme pilha de passos matemáticos simples (multiplicar e somar) cujos números são ajustados até o resultado sair certo. O **transformer** é o desenho que quase todos os modelos de IA modernos usam, publicado por investigadores da Google em 2017. O seu truque principal, a **atenção**, permite a cada palavra olhar para trás, para todas as palavras anteriores, e perceber o que significam em conjunto, por exemplo a que se refere "ele".

Quase todos os LLMs são **transformers só com descodificador** (*decoder-only*; a arquitetura "Attention Is All You
Need" de 2017, a metade descodificadora). Conceptualmente, é uma pilha de **camadas** (blocos) idênticas, de 30 a
mais de 120. Cada camada refina um vetor por posição de token:

**Para programadores:**

```
tokens -> embeddings -> [ layer 1 ] -> [ layer 2 ] -> ... -> [ layer N ] -> output head -> next-token probabilities

each layer:
    x = x + Attention(norm(x))      # tokens look at earlier tokens
    x = x + FeedForward(norm(x))    # each token is processed on its own (the "MLP")
```

> 📖 **A mesma ideia, sem código.** Imagine uma linha de montagem com 30 a 120 estações. Cada pedaço de palavra entra como uma lista de números. Em cada estação acontecem duas coisas: primeiro os pedaços de palavra comparam notas com os anteriores (atenção: "que palavras anteriores me interessam?"), depois cada um é refinado sozinho com o que o modelo aprendeu no treino. Depois da última estação, o resultado transforma-se na lista ordenada de possíveis pedaços de palavra seguintes.

### Atenção (misturar informação entre tokens)

Para cada token, a camada calcula três vetores por multiplicação de matrizes: uma **consulta** (*query*: o que
procuro), uma **chave** (*key*: o que contenho) e um **valor** (*value*: o que transmito). Cada token compara a sua
consulta com as chaves de todos os tokens *anteriores* (produtos internos, depois *softmax*) e faz uma média ponderada
dos respetivos valores.

- É uma pesquisa aprendida, suave e endereçada pelo conteúdo, feita em paralelo por muitas **cabeças** (por exemplo
  32 a 128), cada uma livre de aprender um tipo diferente de relação (sintaxe, correferência, "que variável é esta").
- É **causal**: um token só pode olhar para trás. É isso que torna honesto o treino de previsão do próximo token.
- O custo cresce com o quadrado do comprimento da sequência durante o processamento do pedido. O contexto longo é
  caro, e existe muita engenharia (FlashAttention, *grouped-query attention*, janelas deslizantes, atenção esparsa e
  linear) para o domar.

### Feed-forward (o MLP)

Uma rede de duas camadas aplicada a cada posição de forma independente, normalmente 3 a 4 vezes mais larga do que a
dimensão do modelo. **A maior parte dos parâmetros está aqui**, e é aqui que parece estar guardado grande parte do
"conhecimento". É também a parte que a Mistura de Especialistas (secção 7) substitui.

### Porque venceu esta arquitetura

O treino processa todas as posições de uma sequência em paralelo, o que encaixa perfeitamente no hardware de matrizes
das GPUs. Escala: o desempenho melhora de forma previsível à medida que se acrescentam parâmetros, dados e computação
(as **leis de escala**). Existem alternativas, como os modelos de espaço de estados (Mamba) e híbridos, e alguns
modelos de 2026 misturam-nas para o contexto longo, mas o transformer continua a ser a espinha dorsal.

---

## 4. Treino: como se faz um modelo

> 💡 **Em palavras simples.** O **treino** é a forma como o modelo aprende: mostram-lhe texto, ele faz uma previsão, dizem-lhe quanto errou, e os seus números internos são ligeiramente ajustados. Isto repete-se biliões de vezes. O fabricante fá-lo uma vez, a um custo de milhões; usar o modelo depois não o altera.

Treinar significa ajustar os parâmetros por descida do gradiente, para que as previsões do modelo melhorem.
Acontece por etapas.

### 4.1 Pré-treino (a parte cara)

- **Dados:** biliões de tokens (os modelos modernos usam 15 a mais de 40 biliões) de texto da web, livros, código,
  artigos científicos e, cada vez mais, dados sintéticos gerados por outros modelos. Limpar, eliminar duplicados e
  misturar os dados é uma parte importante do trabalho.
- **Objetivo:** prever o próximo token. A perda é a entropia cruzada entre a distribuição prevista e o token
  seguinte real. É *autossupervisionado*: o texto é a sua própria etiqueta, por isso não é preciso anotação humana.
- **Computação:** cerca de **6 × parâmetros × tokens de treino** operações de vírgula flutuante. Um modelo de 70B com
  15 biliões de tokens são cerca de 6 × 70e9 × 15e12 ≈ 6,3e24 FLOPs, o que significa semanas em milhares de GPUs e
  dezenas de milhões de dólares. Os treinos de fronteira são 10 a 100 vezes isso.
- **Resultado:** um **modelo base**. É um corretor automático excelente. Conhece gramática, factos, código e padrões de
  raciocínio, mas não segue instruções. Faça-lhe uma pergunta e pode continuar com mais perguntas.

A regra "Chinchilla" (cerca de 20 tokens por parâmetro) é a dimensão de treino ótima em computação. Os modelos
modernos treinam muito para além disso (por exemplo, modelos de 8B com mais de 15 biliões de tokens, cerca de 2000
tokens por parâmetro). Custa mais no treino, mas obtém-se um modelo mais pequeno que fica mais barato de usar para sempre.

### 4.2 Treino intermédio (comum desde 2024)

Uma continuação do pré-treino com dados selecionados e de maior qualidade: mais código e matemática, documentos longos
para alargar a janela de contexto, e registos de raciocínio. É a ponte entre o modelo base em bruto e o pós-treino.

### 4.3 Ajuste fino supervisionado (SFT, ou ajuste por instruções)

> 💡 **Em palavras simples.** O **ajuste fino** são aulas extra numa competência específica depois da educação geral. O **RLHF** (secção seguinte) é aprender com avaliações: pessoas classificam respostas, e o modelo é recompensado pelo tipo de respostas que as pessoas preferem.

Continua-se a treinar com dezenas de milhares a milhões de exemplos no formato *(instrução, boa resposta)*, conversas
com várias trocas e chamadas a ferramentas. O modelo aprende o papel de assistente, o modelo de conversa e quando
parar. É barato comparado com o pré-treino. A **destilação** é uma variante comum: treinar um modelo mais pequeno com
as respostas de um maior. É assim que os modelos pequenos ficam surpreendentemente bons.

### 4.4 Ajuste de preferências (RLHF, DPO)

O SFT ensina o formato. O ajuste de preferências ensina "melhor versus pior":

- **RLHF** (aprendizagem por reforço com feedback humano): pessoas comparam duas respostas. Um **modelo de
  recompensa** aprende a prever a sua preferência, e o LLM é otimizado com RL (por exemplo PPO) para obter uma
  recompensa alta, com uma penalização por se afastar demasiado do modelo SFT.
- O **DPO** e métodos semelhantes dispensam o modelo de recompensa separado e otimizam diretamente sobre os pares de
  preferência. É mais simples e muito usado.
- **RLAIF / IA Constitucional**: parte das avaliações vem de uma IA que julga segundo princípios escritos, o que é
  mais barato e mais consistente do que só a anotação humana.

Esta etapa molda a utilidade, o tom, a honestidade e o comportamento de segurança (incluindo as recusas).

### 4.5 Aprendizagem por reforço com recompensas verificáveis (o motor de 2025 a 2026)

> 💡 **Em palavras simples.** Um modelo de **raciocínio** (ou que "pensa") escreve o seu raciocínio antes de responder, como um aluno que mostra os passos. É mais lento e mais caro, mas acerta mais vezes nos problemas difíceis.

Os maiores saltos de capacidade dos últimos dois anos vêm de RL em tarefas em que a correção pode ser **verificada
automaticamente**: matemática com respostas conhecidas, código que tem de passar testes, tarefas de agentes em
ambientes isolados com um resultado mensurável. O modelo tenta, recebe uma recompensa se tiver sucesso, e as
estratégias que resultam são reforçadas.

Foi isto que produziu os **modelos de raciocínio** (modos de "pensamento"). O modelo aprende a escrever uma longa
cadeia de pensamento interna antes de responder: planear, tentar, verificar e voltar atrás. Mais tokens de pensamento
no momento da inferência dão normalmente melhores respostas em problemas difíceis. Chama-se a isto escalar a
**computação em tempo de teste**, um segundo eixo de escala a par do tamanho do modelo.

### 4.6 Avaliação de segurança e lançamento

*Red-teaming*, avaliações de capacidades (ciber, bio, autonomia), fichas de sistema. Depois, disponibilização através
de uma API, ou publicação dos pesos.

### Tabela-resumo

| Etapa | Dados | Parte do custo | O que acrescenta |
|---|---|---|---|
| Pré-treino | Biliões de tokens em bruto | A maior parte | Conhecimento, linguagem, capacidade em bruto |
| Treino intermédio | Dados selecionados, longos, de raciocínio | Pequena a média | Qualidade, contexto longo |
| SFT | Exemplos de instruções e conversas | Pequena | Segue instruções, formato de conversa |
| Ajuste de preferências | Pares de respostas ordenados | Pequena | Comportamento útil, honesto e seguro |
| RL (verificável) | Tarefas com resultados verificáveis | A crescer depressa | Raciocínio, programação, capacidades de agente |

**Os pesos ficam congelados depois do treino.** O modelo não aprende com as suas conversas enquanto funciona. As
funções de "memória" dos produtos são texto guardado e colado de volta no contexto. O conhecimento tem uma **data de
corte**, a não ser que o produto acrescente pesquisa na web ou documentos (ver RAG no glossário).

---

## 5. Inferência: como um modelo responde

> 💡 **Em palavras simples.** **Inferência** significa simplesmente usar o modelo: envia uma pergunta e ele produz uma resposta. Cada conversa com o ChatGPT é inferência. O ***prompt*** é o que envia; a **janela de contexto** é quanto texto o modelo consegue ter à vista de uma vez, a sua memória de trabalho para essa conversa.

Pôr a funcionar um modelo treinado chama-se **inferência**. Tem duas fases.

1. **Pré-preenchimento** (*prefill*). Todo o pedido (instruções de sistema, histórico da conversa, documentos, a sua
   pergunta) é processado numa só passagem paralela. É limitado pela computação e rápido por token. Produz a
   **cache KV**, as chaves e valores de cada token do pedido em cada camada, para não serem recalculados.
2. **Descodificação** (*decode*). Os tokens são gerados um a um. Cada passo lê *todos* os pesos ativos da memória para
   produzir um token. É **limitado pela largura de banda da memória**, e é por isso que os tokens de saída são mais
   lentos e custam 3 a 5 vezes mais do que os de entrada.

### Amostragem

O modelo produz probabilidades. A aplicação escolhe um token:

- A **temperatura** torna a distribuição mais nítida (baixa) ou mais plana (alta). 0 é quase determinístico.
- **Top-p / top-k** restringem a amostragem aos candidatos mais prováveis.
- O mesmo pedido, execuções diferentes, resultados diferentes: isso é amostragem, não um erro.

### O que é realmente uma "conversa"

Não existe estado de sessão dentro do modelo. Cada pedido envia de novo **a conversa inteira** como tokens. A cache KV
e a **cache de prompts** das APIs tornam baratos os prefixos repetidos. Conversas mais longas custam mais e, a partir de
certo comprimento, a atenção do modelo aos pormenores iniciais degrada-se.

### Ferramentas e agentes

> 💡 **Em palavras simples.** Um **agente** é uma IA que pode agir, e não apenas falar: pesquisar na web, executar código, editar ficheiros. O Claude Code é um exemplo: lê e altera código por si.

Os modelos são treinados para emitir **chamadas a ferramentas** estruturadas (por exemplo JSON com o nome de uma
função e os argumentos). A aplicação executa a ferramenta (pesquisa, execução de código, uma *shell*, uma base de
dados) e devolve o resultado ao contexto. Um **agente** é apenas este ciclo a correr durante muitos passos com um
objetivo. Protocolos como o **MCP** (*Model Context Protocol*) normalizam a forma como as ferramentas são expostas aos modelos.

### Regra prática de velocidade (útil para modelos locais)

**Para programadores:**

```
max decode speed (tokens/s) ≈ memory bandwidth (GB/s) / bytes of active weights read per token (GB)
```

> 📖 **A mesma ideia, sem código.** Para escrever cada pedaço de palavra, o computador tem de ler o modelo inteiro da memória uma vez. Por isso, a velocidade depende sobretudo da rapidez da memória comparada com o tamanho do modelo: memória rápida e modelo pequeno dão respostas rápidas, memória lenta e modelo enorme dão respostas lentas. É como um bibliotecário que tem de percorrer a biblioteca inteira por cada palavra.

Exemplo: um Mac com 400 GB/s de memória unificada a correr um modelo de 8B quantizado com 5 GB chega, no máximo, a
cerca de 80 tokens/s. Os números reais são mais baixos, mas a proporção explica porque é que a largura de banda da
memória importa mais do que os FLOPs em bruto numa conversa.

---

## 6. Parâmetros: o que significa realmente 8B vs 52B

> 💡 **Em palavras simples.** Os **parâmetros** são os números internos que o modelo aprendeu, um pouco como a força das ligações num cérebro. "8B" significa 8 mil milhões deles (B de *billion*). Pense nisso como a cilindrada de um motor: mais parâmetros significam normalmente mais conhecimento e capacidade, mas também mais memória, respostas mais lentas e custo mais alto.

"B" significa mil milhões (*billion*) de parâmetros. Cada parâmetro é um número numa matriz de pesos. O número de
parâmetros é o melhor indicador aproximado da capacidade de um modelo, mas não conta a história toda.

### 6.1 Memória

> 💡 **Em palavras simples.** Uma **GPU** (placa gráfica) é o chip que faz depressa as contas da IA. A **VRAM** é a memória própria da GPU: o modelo tem de caber nela para correr depressa. A **memória unificada** (Macs com Apple Silicon e alguns PCs novos) é uma única reserva partilhada pelo processador e pela GPU, por isso cabem modelos muito maiores.

A memória para os pesos é simplesmente **parâmetros × bytes por parâmetro**:

| Precisão | Bytes/parâmetro | Modelo 8B | Modelo 52B | Modelo 400B |
|---|---|---|---|---|
| FP32 (cópia mestra no treino) | 4 | 32 GB | 208 GB | 1,6 TB |
| BF16 / FP16 (padrão) | 2 | 16 GB | 104 GB | 800 GB |
| FP8 / INT8 | 1 | 8 GB | 52 GB | 400 GB |
| 4 bits (Q4, NF4, MXFP4) | ~0,55 incl. sobrecarga | ~4,5 GB | ~29 GB | ~220 GB |

Além dos pesos, é preciso a **cache KV**, que cresce com o comprimento do contexto e o número de utilizadores em
paralelo:

**Para programadores:**

```
KV cache bytes ≈ 2 (K and V) × layers × kv_heads × head_dim × context_tokens × bytes_per_value
```

> 📖 **A mesma ideia, sem código.** Enquanto escreve, o modelo guarda notas sobre cada pedaço de palavra da conversa para não repetir esse trabalho. As notas crescem com o comprimento da conversa, por isso um documento muito longo pode precisar de tanta memória como o próprio modelo.

Para um modelo típico de 8B (32 camadas, 8 cabeças KV, head_dim 128, FP16), são cerca de 128 KB por token, por isso
um contexto de 32 mil tokens precisa de cerca de 4 GB além dos pesos. Contextos longos podem precisar de mais memória
do que o próprio modelo.

O **treino** precisa de muito mais: pesos, gradientes e estado do otimizador (o Adam guarda dois números extra por
parâmetro) somam cerca de 16 bytes por parâmetro, antes das ativações. Um modelo de 8B precisa de mais de 128 GB para
um ajuste fino completo, e é por isso que se usa **LoRA / QLoRA** (treinar pequenas matrizes adaptadoras sobre pesos
congelados, possivelmente em 4 bits).

### 6.2 O que corre onde, e quanto custa

Estas tabelas assumem que **ainda não tem nada** e compra uma máquina completa, nova e pronta a funcionar, a preço
cheio. Destinam-se a quem está a decidir se vale a pena correr modelos de IA em casa, por exemplo para alimentar um
agente como o OpenClaw, em vez de pagar uma subscrição. A secção 6.2d responde à verdadeira pergunta: o que se ganha ou
se perde em comparação com um plano de 20 $ por mês.

> **Preços: preços de lançamento (tabela) em USD para um sistema completo, por coerência.** Os preços de mercado em
> dezembro de 2026 são muito mais altos devido a uma escassez mundial de memória (DRAM): por exemplo, uma placa RTX 5090
> sozinha vende-se por 3000 a mais de 5000 $ (preço de lançamento 1999 $), os mini PCs AMD de 128 GB por 2500 a 3400 $,
> um DGX Spark por cerca de 4700 $ e uma RTX Pro 6000 por 12 000 a 16 000 $. A Apple retirou os Mac Studio M3 Ultra de
> 256 e 512 GB a meio de 2026; o Mac Studio M5 Ultra (setembro de 2026, a partir de 5499 $ com 96 GB) trouxe de volta os
> 512 GB em outubro. Confirme os preços reais antes de comprar.

Como ler as tabelas:

- **Ano do modelo** é quando essa máquina (ou as suas peças principais) saiu. Os processadores dos PCs estão um degrau
  abaixo do topo desse ano (cerca de 80% do melhor), como compra a maioria das pessoas.
- **Memória para modelos** é a que o modelo, a sua cache KV e o sistema têm de partilhar. "Maior modelo" assume
  quantização a 4 bits (secção 6.3) e deixa cerca de 20% livres para o contexto.
- **$ por GB** = preço ÷ memória para modelos. É o melhor número único de "eficiência de preço" para *o que cabe*.
- **Velocidade** é para um utilizador, a gerar texto, a 4 bits. Os resultados reais ficam em cerca de 55 a 70% do teto
  de largura de banda da secção 5. Denso 14B ≈ classe Qwen 14B. Denso 30B ≈ classe Qwen 3.8 27B. Denso 70B ≈ classe
  Llama 3.3 70B. MoE 120B ≈ gpt-oss-120b (5B ativos), e é por isso que corre depressa em memória lenta (secção 7).
- **Consumo** é em carga. Em repouso é muito mais baixo (10 a 60 W para uma máquina doméstica, 100 a 200 W para um servidor).

#### 6.2a Laboratório doméstico: um PC ou Mac na secretária

| Opção | Ano do modelo | Exemplo de hardware (sistema completo) | Memória para modelos (largura de banda) | Preço | $ por GB | Maior modelo (4 bits) | Velocidade aproximada (tokens/s) | Consumo, ruído |
|---|---|---|---|---|---|---|---|---|
| **MacBook Air M2** | 2022 | MacBook Air M2, 16 GB (8 GB era a base, mas é pouco para IA local) | ~11 GB unificada (100 GB/s) | ~$1,399 | ~$125 | ~8B | 8B: ~10 a 12 | 20 a 30 W, silencioso |
| **MacBook Pro M4** | 2024 | MacBook Pro 14" M4, 32 GB | ~22 GB unificada (120 GB/s) | ~$1,999 | ~$90 | ~14B denso; ~30B MoE com poucos ativos (ex. 30B-A3B) | 8B: ~14; 14B: ~8; 30B-A3B: ~25 a 35 | 30 a 40 W, quase silencioso |
| **MacBook Pro M6** | 2026 | MacBook Pro 14" M6, 24 GB | ~16 GB unificada (170 GB/s) | ~$2,199 | ~$135 | ~14B denso; ~30B-A3B MoE (à justa) | 8B: ~20; 14B: ~12 | 30 a 40 W, quase silencioso |
| **Portátil Windows, 32 GB** | 2025 | Portátil Ryzen AI 7 ou Core Ultra 7, 32 GB | ~20 GB (100 a 120 GB/s) | ~$1,500 | ~$75 | ~14B denso; ~30B-A3B MoE | 8B: ~12; 14B: ~7 | 30 a 60 W, silencioso |
| **PC de jogos AM4** | 2021 | Ryzen 7 5800X, 16 GB DDR4, RTX 3060 12 GB | 12 GB VRAM (360 GB/s) | ~$1,200 | ~$100 | ~14B | 8B: ~40; 14B: ~22 | ~250 W, audível |
| **PC de jogos AM5** | 2024 | Ryzen 9 7900X, 32 GB DDR5, RTX 4070 Super 12 GB | 12 GB VRAM (504 GB/s) | ~$1,700 | ~$140 | ~14B | 8B: ~55; 14B: ~35 | ~350 W, audível |
| **PC de jogos de entrada** | 2025 | Ryzen 7 9700X, 32 GB DDR5, RTX 5060 Ti 16 GB | 16 GB VRAM (448 GB/s) | ~$1,300 | ~$80 | ~20B | 8B: ~50; 14B: ~30 | ~300 W, audível |
| **PC de jogos topo** | 2025 | Ryzen 9 9900X, 64 GB DDR5, RTX 5090 32 GB | 32 GB VRAM (1792 GB/s) | ~$3,500 | ~$110 | ~45B | 30B: ~60; 70B: não cabe | ~600 W, ruidoso em carga |
| **Mini PC AMD** | 2025 | Ryzen AI Max+ 395, 128 GB (Framework Desktop, GMKtec Evo X2, Corsair AI Workstation 300) | ~110 GB unificada (256 GB/s) | ~$2,000 | ~$18 | ~120B denso; ~200B MoE | 30B: ~8 a 10; 70B: ~4; MoE 120B: ~30 a 40 | ~150 W, silencioso |
| **Mini PC NVIDIA** | 2025 | DGX Spark (ou versões de parceiros), 128 GB | ~110 GB unificada (273 GB/s) | $3,999 | ~$36 | ~120B denso; ~200B MoE | 30B: ~10; 70B: ~5; MoE 120B: ~30 a 40 | ~240 W, silencioso. Lê os pedidos mais depressa do que a máquina AMD, software NVIDIA (CUDA) completo. |
| **Mac Studio, 128 GB** | 2025 | Mac Studio M4 Max 128 GB | ~100 GB unificada (546 GB/s) | ~$3,500 | ~$35 | ~120B denso; ~200B MoE | 30B: ~25 a 40; 70B: ~12 a 18; MoE 120B: ~50+ | ~150 W, quase silencioso |
| **Mini PC AMD grande** | 2026 | Framework Desktop com Ryzen AI Max+ PRO 495, 192 GB | ~170 GB unificada | $6,799 | ~$40 | ~300B MoE | Velocidade por GB semelhante à do 395 | ~150 W, silencioso |

**Veredicto para casa:** portáteis e PCs de jogos comuns, antigos ou novos, ficam-se por modelos de cerca de 14 a 20B:
bons para conversa e tarefas simples, fracos para agentes (6.2d). Em *capacidade por dólar*, o mini PC AMD de 128 GB
ganha claramente. Em *velocidade* com modelos pequenos, ganha um PC de jogos, mas a memória gráfica limita o tamanho do
modelo. Um Mac Studio de 128 GB é o melhor compromisso geral (rápido, silencioso), mais ou menos ao preço do DGX Spark.

#### 6.2b Servidor pequeno: uma máquina num armário ou bastidor

As três primeiras linhas são servidores **usados**, montados com peças antigas de centros de dados; as restantes são
**novas**. Juntas mostram o compromisso: o usado é muito mais barato por GB, o novo é mais rápido, mais silencioso por
GB e tem garantia.

| Opção | Ano do modelo | Exemplo de hardware (sistema completo) | Memória para modelos (largura de banda) | Preço | $ por GB | Maior modelo (4 bits) | Velocidade aproximada (tokens/s) | Consumo, ruído |
|---|---|---|---|---|---|---|---|---|
| **EPYC usado, só CPU** | Peças de 2019 a 2021, compradas usadas | AMD EPYC 7002/7003 (32 a 64 núcleos), 8 × 64 GB DDR4 ECC | 512 GB de RAM (~150 a 200 GB/s) | ~$2,500 (usado, início de 2025) | ~$5 | ~700B MoE (classe DeepSeek R1 / V3, GLM-5) | MoE 600B+: ~4 a 5; pedidos longos lentos de ler | 250 a 400 W, ruidoso |
| **EPYC usado + 1 a 2 GPUs** | Peças de 2019 a 2021, compradas usadas | Como acima (ou 768 GB a 1 TB de RAM) + 1 a 2 RTX 3090 para as camadas partilhadas | 512 GB a 1 TB de RAM + 24 a 48 GB VRAM | $4,000 a $7,500 | ~$7 | ~700B MoE (512 GB) a ~1,6T MoE (1 TB, ex. DeepSeek V4 Pro a 4 bits) | MoE grande: ~8 a 15; leitura de pedidos muito mais rápida | 500 a 900 W, ruidoso |
| **4 × RTX 3090** | GPUs de 2020 | Workstation ou placa de servidor, 4 × RTX 3090, 128 GB RAM | 96 GB VRAM (936 GB/s cada) | ~$8,000 (4 × $1,499 de lançamento + plataforma) | ~$85 | ~120B denso; ~150B MoE | 70B: ~15 a 25; MoE 120B: ~60+; serve alguns utilizadores ao mesmo tempo | 1,2 a 1,5 kW, ruidoso, quente; pode precisar de circuito próprio |
| **Servidor CPU novo** | 2025 | AMD EPYC 9005 (32 a 64 núcleos), 768 GB DDR5 em 12 canais, sem GPU | ~700 GB de RAM (~460 GB/s) | ~$9,000 | ~$13 | ~1T MoE (classe DeepSeek R1 / V3, GLM-5, Kimi K2) | MoE grande: ~8 a 12; pedidos longos lentos de ler | 350 a 500 W, ruidoso |
| **Servidor CPU novo + GPU** | 2025 | Como acima + 1 × RTX 5090 para as camadas partilhadas e a leitura dos pedidos | ~700 GB RAM + 32 GB VRAM | ~$11,000 | ~$15 | ~1T MoE | MoE grande: ~12 a 20; leitura de pedidos muito mais rápida | 700 a 1000 W, ruidoso |
| **4 × RTX 5090** | 2025 | Workstation ou placa de servidor, 4 × RTX 5090, 128 GB RAM | 128 GB VRAM (1792 GB/s cada) | ~$12,000 | ~$95 | ~150B denso; ~200B MoE | 70B: ~30+; MoE 120B: ~100+; serve alguns utilizadores ao mesmo tempo | ~2,5 kW, ruidoso, quente; precisa de circuito próprio |
| **1 × RTX Pro 6000 Blackwell** | 2025 | Workstation ou servidor 2U, 1 × RTX Pro 6000 (96 GB) | 96 GB VRAM (1792 GB/s) | ~$11,500 | ~$120 | ~120B denso; ~150B MoE | 30B: ~70; 70B: ~30; MoE 120B: ~160 | ~600 a 800 W, moderado |
| **4 × RTX Pro 6000** | 2025 | Servidor GPU 4U | 384 GB VRAM | ~$44,000 | ~$115 | ~600B MoE | MoE grande: rápido; serve uma equipa pequena | 2,5 a 3 kW, muito ruidoso; precisa de sala de servidores |

**Veredicto para servidores:** um servidor com muita RAM, usado ou novo, é a forma mais barata de correr *os maiores*
modelos abertos, mas devagar e com ruído. Os servidores com GPU são rápidos, mas custam 8 a 20 vezes mais por GB. Os
modelos de topo de 2026, com 1 a 3 biliões de parâmetros (Kimi K3, DeepSeek V4 Pro), estão no limite ou para lá do
limite de qualquer máquina individual.

#### 6.2c Custo de funcionamento e comparação com a API

- **Eletricidade:** watts × horas × preço por kWh. Um mini PC de 150 W ocupado 4 horas por dia gasta cerca de 18 kWh
  por mês, cerca de 4 $ a 0,20 $/kWh. Um servidor de 400 W ligado 24 horas por dia gasta cerca de 290 kWh por mês,
  cerca de 58 $. Consulte o seu próprio tarifário.
- **Contra o pagamento por uso (API, secção 9.4):** 5000 $ compram cerca de 250 milhões de tokens de saída de um modelo
  de fronteira a 20 $ por milhão, ou milhares de milhões de tokens de um modelo aberto barato como o DeepSeek V4.1
  Flash. Uma máquina doméstica a produzir 30 tokens/s sem parar faz cerca de 78 milhões de tokens por mês.
- **O hardware desvaloriza.** Ao fim de 3 a 4 anos corre os modelos novos dessa altura devagar ou nem os corre,
  enquanto uma subscrição lhe dá sempre o modelo atual.

#### 6.2d Modelo local vs uma subscrição de 20 $ por mês: o que se perde

Um plano de 20 $ por mês (Claude Pro, ChatGPT Plus, Google AI Pro) dá-lhe um **modelo de fronteira** (secção 9.2),
respostas rápidas, contexto longo, pesquisa na web e ferramentas, por 240 $ por ano. Eis o que o mesmo dinheiro em
hardware lhe dá. A coluna "mais ou menos tão bom como" é uma estimativa aproximada a partir de comparações públicas de
*benchmarks*; os resultados reais dependem da tarefa.

| Gasta | Melhor modelo que cabe | Mais ou menos tão bom como os modelos online de | Agentes (OpenClaw e semelhantes) | Como se sente |
|---|---|---|---|---|
| **20 $ por mês** (subscrição) | Fronteira atual (Claude, GPT, Gemini) | Hoje | Fiável em tarefas longas, de vários passos | Rápido: normalmente 50 a 150 tokens/s, documentos longos lidos em segundos |
| **~1300 a 1600 $** (portátil ou PC de entrada) | 8 a 20B | ~2023 | Pouco fiável: erros frequentes nas chamadas a ferramentas, perde o fio à tarefa | Rápido em conversas curtas; tem dificuldade com textos longos |
| **~3500 $** (PC de jogos topo) | ~30B denso | ~meados de 2024 | Utilizável em tarefas curtas e simples | Rápido, mas o contexto está limitado por 32 GB de memória gráfica |
| **~2000 a 4000 $** (AMD, NVIDIA ou Mac de 128 GB) | ~120 a 200B MoE (ex. gpt-oss-120b, Qwen de tamanho médio) | ~final de 2024 a início de 2025 | Viável, mas cada passo pode levar um minuto ou mais a ler um contexto longo de agente (exceto no Mac, que é mais rápido) | Bom para conversar; lento para agentes |
| **~9000 a 12 000 $** (servidor) | 600B a 1T MoE (classe DeepSeek, GLM, Kimi K2) | ~6 a 12 meses atrás | Capaz, mas lento | 8 a 20 tokens/s, ruidoso, gasta energia a sério |

O que isto significa na prática:

- **Dinheiro:** mesmo a máquina útil mais barata custa tanto como 5 a 8 anos de um plano de 20 $, mais eletricidade, e
  estará desatualizada em 3 a 4. As máquinas de 128 GB custam 8 a 17 anos de subscrição.
- **Qualidade:** o que cabe em casa está cerca de **1 a 2 anos atrás** da fronteira. Os melhores modelos abertos estão
  só 3 a 7 meses atrás (secção 9.1), mas precisam de um servidor.
- **Velocidade:** uma subscrição responde em segundos. Uma máquina doméstica que aguente um modelo razoável escreve
  muitas vezes a 5 a 40 tokens/s e pode levar minutos a ler um documento longo.
- **Os agentes são o caso mais difícil.** Um agente como o OpenClaw envia um pedido grande (instruções, lista de
  ferramentas, histórico, ficheiros) em *cada* passo, e precisa que o modelo chame ferramentas corretamente muitas
  vezes seguidas. É exatamente aí que os modelos pequenos mais falham e o hardware lento mais prejudica. Modelos mais
  fracos também são mais fáceis de desviar por injeção de prompts (secção 8), e um agente tem normalmente acesso aos
  seus ficheiros e contas.
- **Limites do plano de 20 $:** tem limites de utilização. Um uso intensivo de agentes pode exigir um plano superior
  (100 a 200 $ por mês) ou acesso à API com pagamento por uso. Mesmo assim, uma API de um modelo aberto barato
  (secção 9.4) costuma custar menos do que comprar hardware.
- **Quando o local compensa:** **privacidade** (os documentos nunca saem de casa), uso **offline**, **aprender e
  experimentar**, pequenas tarefas ilimitadas (ordenar, etiquetar, resumir ficheiros privados), ou como alternativa
  quando o serviço online está em baixo. Muita gente combina as duas: uma subscrição para o trabalho difícil, um
  modelo local pequeno para tarefas privadas ou em volume.

### 6.3 Quantização

> 💡 **Em palavras simples.** A **quantização** é compressão para modelos, como guardar uma fotografia em JPEG em vez de RAW: o ficheiro fica muito mais pequeno e a qualidade baixa só ligeiramente.

A quantização guarda os pesos com menos bits (8, 6, 5, 4, até 2 a 3) mais fatores de escala por bloco.

- **8 bits:** praticamente sem perda de qualidade.
- **4 bits:** pequena perda na maioria das tarefas, o ponto ideal habitual para uso local. Alguns modelos são agora
  *treinados* para correr a 4 bits (por exemplo MXFP4), o que reduz ainda mais a perda.
- **Abaixo de 4 bits:** degradação visível, sobretudo em raciocínio, código e línguas que não o inglês.
- Regra prática: **um modelo maior a 4 bits costuma ganhar a um modelo mais pequeno a 16 bits** que ocupe a mesma memória.

Formatos comuns: GGUF (llama.cpp / Ollama), MLX (Apple Silicon), AWQ / GPTQ (servidores com GPU).

### 6.4 Qualidade

Mais parâmetros significam, em geral:

- Mais conhecimento guardado (menos factos alucinados sobre temas obscuros).
- Melhor raciocínio em vários passos, melhor cumprimento de instruções e mais robustez perante pedidos confusos.
- Melhor capacidade multilingue.

Mas o número de parâmetros é um mau termo de comparação *entre* famílias de modelos e entre anos. Um modelo de 8B de
2026 treinado com 20 biliões de tokens e bom RL pode bater um modelo de 70B de 2023. A qualidade dos dados, os tokens
de treino, o pós-treino e o RL importam tanto como o tamanho. Compare modelos com ***benchmarks* e as suas próprias
tarefas**, não pelo número de parâmetros.

Expectativas aproximadas hoje:

- **1 a 4B:** tarefas no próprio dispositivo: classificação, extração, autocompletar, conversa simples. Fraco em factos.
- **7 a 14B:** um assistente local capaz para resumos, rascunhos e código simples. Erra em raciocínios difíceis.
- **25 a 70B:** uso geral sólido. Os bons modelos abertos desta gama aproximam-se dos modelos comerciais de há 1 a 2 anos.
- **Centenas de milhares de milhões a biliões (sobretudo MoE):** território de fronteira, aberto e fechado.

### 6.5 Custo

- **Computação de inferência** ≈ **2 × parâmetros ativos** FLOPs por token. Um modelo denso de 52B custa cerca de 6,5
  vezes mais por token do que um de 8B, e é mais lento.
- **Os preços das APIs** refletem isso. Os modelos pequenos custam cêntimos por milhão de tokens, e os de fronteira
  dólares a dezenas de dólares por milhão de tokens de saída (ver secção 9.4).
- **Alojamento próprio:** o custo é hardware mais eletricidade, e compensa sobretudo pela privacidade, pelo uso offline
  ou por volumes muito altos e constantes. Para uso ocasional, as APIs costumam sair mais baratas do que o hardware.

### 6.6 O que um bom PC doméstico conseguia correr, 2018 a 2026

Cada linha é uma **boa máquina realista** desse ano, não uma no máximo: o processador e a placa gráfica estão um degrau
abaixo do topo desse ano (cerca de 80% do melhor), e a memória é a que uma máquina dessas tinha normalmente. A RAM do
sistema pouco muda o que um PC consegue correr, porque o modelo tem de caber na memória da placa gráfica. "Maior modelo"
significa a 4 bits com um contexto modesto, usando o software atual (llama.cpp, Ollama, MLX). Antes de 2023 esse
software não existia e quase não havia bons modelos abertos para correr, por isso as primeiras linhas descrevem o que o
hardware *conseguiria* conter.

A regra por detrás dos números: **memória utilizável ÷ ~0,55 bytes por parâmetro**, deixando cerca de 20% livres para a
cache KV. A **velocidade** vem da largura de banda da memória (secção 5): para um modelo de 8B a 4 bits (~5 GB), divida
a largura de banda por 5 para obter um teto em tokens por segundo. Os modelos de topo de cada ano estão entre
parênteses, como referência.

**Orçamento: cerca de 2000 $ por máquina.** O custo é uma estimativa aproximada do computador inteiro aos preços de
lançamento desse ano (processador, placa-mãe, memória, placa gráfica, fonte, caixa e SSD; sem monitor). Quando uma
máquina passava dos 2000 $, o processador ou a memória desceram mais um degrau; a placa gráfica manteve-se, porque é ela
que decide que modelos cabem.

| Ano | CPU e RAM do sistema | GPU (VRAM, largura de banda) | Custo total estimado | Maior modelo (4 bits) | Modelos abertos da época |
|---|---|---|---|---|---|
| **2018** | Core i7-8700K ou Ryzen 7 2700X (topo: Core i9-9900K); 8 GB DDR4 | RTX 2080 (8 GB, 448 GB/s) (topo: 2080 Ti, 11 GB) | ~$1,550 | ~8 a 10B | GPT-2 (1,5B, 2019), BERT. Ainda nada capaz de conversar. |
| **2020** | Ryzen 7 5800X (topo: Ryzen 9 5950X); 16 GB DDR4 | RTX 3080 (10 GB, 760 GB/s) (topo: 3090, 24 GB) | ~$1,650 | ~13B | GPT-J 6B (2021), GPT-NeoX 20B (2022). Só modelos base em bruto. |
| **2022** | Core i5-13600K (mais um degrau abaixo, para caber no orçamento; topo: Ryzen 9 7950X); 16 GB DDR5 | RTX 4080 (16 GB, 717 GB/s) (topo: 4090, 24 GB) | ~$1,990 | ~20B | O LLaMA 1 foi divulgado e o llama.cpp surgiu no início de 2023: começa a IA local. |
| **2022** (Mac) | Mac Studio M1 Max, 32 GB unificada (400 GB/s), a opção M1 Max mais pequena (topo: M1 Ultra, 128 GB) | Mesmo chip | $1,999 | ~30B (à justa) | Igual ao anterior; a memória unificada da Apple deixa a GPU usar quase toda a RAM. |
| **2023** | Mac Studio M2 Max, 32 GB unificada (400 GB/s) (topo: M2 Ultra, 192 GB); ou um PC com Ryzen 7 7700, 16 GB e RTX 4070 Ti (12 GB, 504 GB/s) | | Mac $1,999; PC ~$1,650 | ~30B (à justa) no Mac; ~14B no PC | Llama 2, Mistral 7B, Mixtral 8x7B (primeiro MoE aberto popular). Conversa local utilizável. |
| **2024** | Ryzen 7 7800X3D (topo: Ryzen 9 7950X3D); 16 GB DDR5 | RTX 4080 Super (16 GB, 736 GB/s) (topo: 4090) | ~$1,950 | ~20B | Llama 3 / 3.1 (8B, 70B, 405B), Qwen 2.5, Gemma 2. Um modelo local de 70B aproxima-se do GPT-4 original, mas não cabe aqui. |
| **2025** | Ryzen 7 9700X (mais um degrau abaixo, para caber no orçamento; topo: Ryzen 9 9950X3D); 32 GB DDR5 | RTX 5080 (16 GB, 960 GB/s) (topo: 5090, 32 GB) | ~$1,900 | ~20B | DeepSeek V3 / R1 (MoE de 671B, raciocínio aberto), Qwen 3, gpt-oss-120b / 20b. O gpt-oss-20b cabe. |
| **2025** (unificada) | AMD Ryzen AI Max+ 395 com 64 GB (~256 GB/s), ou Mac mini M4 Pro com 48 GB (273 GB/s) (topo: 128 GB, ou M3 Ultra com 512 GB) | Mesmo chip | AMD ~$1,600; Mac ~$1,800 | ~70B denso (à justa) no AMD; ~50B no Mac | Modelos MoE médios como o Qwen3 30B-A3B correm bem. |
| **2026** | Ryzen 7 9700X ou Core Ultra 7 265K; 32 GB DDR5 | RTX 5080 (16 GB) (topo: 5090) | ~$1,900 (no mercado: ~$2,500+ com a escassez de memória) | ~20B | Qwen 3.8 / 4 em tamanhos pequenos e médios, gpt-oss, Gemma 4, Mistral Small 4. |
| **2026** (unificada) | AMD Ryzen AI Max+ 395 com 128 GB, agora a "caixa de IA" comum (topo: Ryzen AI Max+ PRO 495 com 192 GB, ou Mac Studio M5 Ultra até 512 GB) | Mesmo chip | ~$2,000 (no mercado: $2,500 a $3,400) | ~120B denso; ~200B MoE (ex. gpt-oss-120b) | Os modelos de topo de 1 a 3 biliões de parâmetros (Kimi K3, DeepSeek V4 Pro) não cabem em nenhum PC ou Mac doméstico (ver 6.2b para servidores). |

O que a tabela mostra:

- **O gargalo é a memória gráfica, não o CPU.** Uma placa de jogos realista passou de 8 GB (2018) para apenas 16 GB
  (2026): o dobro em oito anos. A maioria dos bons PCs domésticos continua a ficar-se por modelos de cerca de 20B. O CPU
  pouco importa para LLMs locais, a não ser como alternativa lenta.
- **A memória unificada mudou o jogo.** O Apple Silicon (desde 2022) e depois o AMD Strix Halo e o NVIDIA DGX Spark
  (2025) deixam a GPU usar a maior parte da memória do sistema, por isso uma máquina de preço médio com 64 a 128 GB
  aguenta modelos 3 a 6 vezes maiores do que um PC de jogos. As GPUs dedicadas são mais rápidas por token; as máquinas
  de memória unificada aguentam modelos muito maiores. Os modelos MoE (secção 7) dão-se especialmente bem com memória
  unificada, porque só os especialistas ativos são lidos para cada token.
- **O software e os modelos melhoraram mais do que o hardware.** Uma RTX 3080 de 2020 corre os modelos atuais de 8 a
  12B, que batem o GPT-3.5, o modelo com que o ChatGPT foi lançado em 2022. A mesma placa só corria modelos base fracos
  quando foi lançada.
- **Os modelos abertos de fronteira ultrapassaram a casa.** Só um Mac no máximo (512 GB, cerca de 10 000 $) chegou a
  conter o melhor modelo aberto, em 2025. Os modelos de topo de 2026, com mais de 1 bilião de parâmetros, precisam de
  várias centenas de GB mesmo a 4 bits, por isso só correm em casa em versões reduzidas ("destiladas" ou irmãos mais
  pequenos).

---

## 7. Mistura de Especialistas (MoE)

> 💡 **Em palavras simples.** Um modelo de **Mistura de Especialistas** é como uma grande empresa com muitos especialistas, em que só alguns trabalham em cada tarefa. Sabe muito (tamanho *total* grande), mas cada resposta só custa o esforço dos poucos especialistas usados (tamanho *ativo* pequeno).

A maioria dos grandes modelos lançados desde 2024, abertos e fechados, são modelos **MoE** (*Mixture of Experts*). Em
vez de um grande bloco *feed-forward* por camada, uma camada MoE tem muitos **especialistas** mais pequenos (por exemplo
64 a 384), e um pequeno **encaminhador** (*router*) escolhe alguns deles (por exemplo 2 a 8) para cada token.

**Para programadores:**

```
token vector -> router -> top-k experts (e.g. 8 of 256) -> weighted sum of their outputs
```

> 📖 **A mesma ideia, sem código.** Cada pedaço de palavra vai a uma rececionista (o encaminhador), que o envia aos poucos especialistas mais indicados, por exemplo 8 em 256. As respostas deles são combinadas. Os outros 248 ficam parados para esse pedaço de palavra, e é por isso que o modelo é rápido para o seu tamanho.

É por isso que os modelos MoE são descritos com dois números, por exemplo **"1T total / 32B ativos"** ou **"35B-A3B"**:

| | Parâmetros totais | Parâmetros ativos (por token) |
|---|---|---|
| Determina | A **memória** necessária (todos os especialistas têm de estar carregados) | A **computação e a velocidade** por token |
| Relaciona-se com | Capacidade de conhecimento | Custo de cada token |

Consequências:

- Um modelo MoE com 300B totais / 15B ativos tem a capacidade de conhecimento de um modelo grande, mas **corre mais ou
  menos à velocidade e ao custo de um modelo denso de 15B**, *se* couberem os 300B inteiros na memória.
- Isso torna o MoE ótimo para os fornecedores (barato por token em escala), e bom para máquinas com muita memória
  relativamente lenta (Macs com muita memória unificada). É mais difícil em GPUs de consumo com pouca VRAM.
- A qualidade fica normalmente entre a de um modelo denso do tamanho ativo e a de um do tamanho total. Uma estimativa
  aproximada comum é a média geométrica: √(total × ativos).
- Os especialistas não são temas arrumados ("o especialista em francês"). O encaminhamento é aprendido e funciona
  sobretudo ao nível do token.

Os modelos **densos** (todos os parâmetros usados em cada token) continuam comuns em tamanhos pequenos (1B a 32B), onde
a simplicidade e a eficiência de memória pesam mais.

---

## 8. Limites, modos de falha e a questão da segurança

> 💡 **Em palavras simples.** Uma **alucinação** é quando a IA afirma algo falso com confiança, porque produz texto plausível e não factos verificados. A **injeção de prompts** são instruções escondidas numa página web, email ou documento que enganam uma IA e a levam a fazer algo que não pediu: a versão IA do *phishing*.

- **Alucinação:** o modelo produz texto plausível, não factos verificados. A ancoragem (pesquisa, documentos,
  citações) e os modos de raciocínio reduzem-na mas não a eliminam. Verifique tudo o que for importante.
- **Data de corte do conhecimento:** os pesos param numa data. Sem ferramentas, o modelo não conhece acontecimentos
  mais recentes.
- **Limites do contexto:** mesmo com janelas de 1 milhão de tokens, a memória e o raciocínio degradam-se em textos
  muito longos.
- **Não determinismo:** a amostragem e o processamento em lotes fazem os resultados variar entre execuções.
- **Injeção de prompts:** o modelo não consegue distinguir com fiabilidade instruções de dados. Texto numa página
  web, email ou ficheiro pode desviar um agente que tenha ferramentas. É o principal risco de segurança da IA com
  agentes. Dê aos agentes o mínimo de privilégios e exija confirmação humana para ações irreversíveis.
- **Tratamento de dados:** tudo o que envia para uma API sai da sua máquina. Verifique as políticas de retenção e de
  treino do fornecedor. Um modelo aberto local mantém os dados no seu hardware.
- **Cadeia de fornecimento:** os pesos descarregados são dados, mas alguns formatos (os antigos `.bin` / `.pt`
  baseados em *pickle*) podem executar código ao serem carregados. Prefira **safetensors** ou GGUF de editores conhecidos.

---

## 9. Retrato do mercado (dezembro de 2026)

> **Última atualização: 6 de dezembro de 2026.** Nomes de modelos, preços e classificações mudam todos os meses. Trate
> tudo o que está aqui como um retrato datado; a versão inglesa é atualizada primeiro.

### 9.1 O panorama geral

> 💡 **Em palavras simples.** Um modelo **fechado** só pode ser usado através da aplicação ou do serviço online pago do fabricante; nunca se recebe o modelo em si (ChatGPT, Claude, Gemini). Um modelo de **pesos abertos** é publicado como um ficheiro que qualquer pessoa pode descarregar e correr no seu computador (DeepSeek, Qwen, Mistral). Uma **API** é a forma como os programas falam com um serviço online; os programadores pagam por token.

- **Dois campos.** Os modelos *fechados (comerciais)* só são acessíveis por API ou aplicação: os pesos ficam privados.
  Os modelos de *pesos abertos* publicam os pesos para descarregar e alojar. "Código aberto" é normalmente um nome
  impróprio: os dados e o código de treino raramente são publicados, e as licenças vão do totalmente permissivo
  (MIT, Apache 2.0) ao restrito (limites de receita, atribuição, usos proibidos).
- **Distância:** os melhores modelos de pesos abertos estão cerca de **3 a 7 meses** atrás da fronteira fechada nos
  índices agregados (Epoch AI, Artificial Analysis). É perto o suficiente para que, em muitas tarefas do dia a dia, os
  modelos abertos sirvam bem por uma fração do preço.
- **Geografia:** a fronteira fechada é americana (Anthropic, OpenAI, Google, xAI). A fronteira de pesos abertos é
  sobretudo **chinesa** (Moonshot/Kimi, DeepSeek, Alibaba/Qwen, Z.ai/GLM, MiniMax, Xiaomi), com a Mistral (França), a
  Meta, a NVIDIA, a Google (Gemma) e a OpenAI (gpt-oss) como fornecedores ocidentais de pesos abertos.
- **Tendências técnicas de 2026:** quase todos os grandes modelos são MoE; contexto de 1 milhão de tokens é comum no
  topo; os modos de raciocínio ("pensamento") são padrão; a programação com agentes e o uso do computador são o
  principal campo de batalha; as famílias de modelos vêm em escalões (um grande modelo de topo mais variantes rápidas e
  mais baratas).

### 9.2 Modelos comerciais (fechados)

| Fabricante | Família de topo atual (dez. 2026) | Notas |
|---|---|---|
| **Anthropic** (Claude) | Claude Fable 5.2 (nov. 2026), Opus 5.5, Sonnet 5.5, Haiku 5.5 | O Fable 5.2 liderava o índice Artificial Analysis no início de dezembro. Forte em programação e agentes. Maior fatia da despesa empresarial em APIs. |
| **OpenAI** (GPT, ChatGPT) | GPT-6.2 Astra e Sol (nov. 2026), GPT-6.1 Terra | Maior base de utilizadores particulares (ChatGPT). Também publica o gpt-oss, de pesos abertos. |
| **Google** (Gemini) | Gemini 4 Neon, Hydrogen, Carbon (out. a nov. 2026), Gemini 4 Live | Integração profunda com Android, Workspace e Pesquisa. Também publica o Gemma 4, de pesos abertos. |
| **xAI** (Grok) | Grok 4.7 (set. 2026) | Incluído no X. |
| **Outros** | Amazon (Ergo 1.0, dez. 2026), Meta (linha fechada Muse Spark), Microsoft (MAI) | Os fornecedores de nuvem também revendem os modelos acima (AWS Bedrock, Google Vertex, Azure). |

Porquê escolher fechado: melhor qualidade nas tarefas mais difíceis, nenhum hardware para gerir, aplicações e
ferramentas cuidadas, acordos empresariais (sem treino com os seus dados, conformidade).

### 9.3 Modelos de pesos abertos

| Modelo (fabricante, país) | Tamanho (total / ativos) | Licença | Notas |
|---|---|---|---|
| **Kimi K3 / K3.1 Pro** (Moonshot, CN) | ~2,8T MoE (K3) | Licença própria Kimi | Melhor modelo aberto nos índices agregados; pesos do K3.1 Pro publicados a 4 de nov. |
| **DeepSeek V4 Pro / V4.1 Flash** (DeepSeek, CN) | 1,6T / 49B; Flash ~284 a 304B / 13B | MIT | APIs muito baratas; licença permissiva. |
| **Qwen 3.8 / Qwen4** (Alibaba, CN) | Até 2,4T / 95B; também 27B denso e 35B-A3B (4 de dez.) | Apache 2.0 (maioria dos tamanhos) | A maior gama de tamanhos; a escolha habitual para uso local. O Qwen4-Max de topo é só por API. |
| **GLM-5.2 / 5.3** (Z.ai, CN) | 744B / 40B; 5.3-Flash 320B / 18B | MIT | Forte em programação. Estado de pesos abertos do GLM-5.4 (2 de dez.) por confirmar. |
| **Muse Spark Open** (Meta, EUA) | 816B / 42B | Muse Model License (restrita) | Out. 2026. O regresso da Meta aos pesos abertos depois de substituir o Llama pela linha fechada Muse. |
| **Mistral Large 4 / Small 4** (Mistral, FR) | O Large 3 tinha 675B / 41B; Small 4 119B / 6,5B | Apache 2.0 | A opção europeia; pesos do Large 4 desde 29 de out. |
| **Nemotron 3 Ultra** (NVIDIA, EUA) | 550B / 55B | Licença aberta NVIDIA | Publica também dados e receitas de treino, invulgarmente aberto. |
| **gpt-oss-120b / 20b** (OpenAI, EUA) | 117B / 5B; 21B / 4B | Apache 2.0 | Ago. 2025, ainda popular para uso local (o 20b corre numa máquina de 16 GB). |
| **Gemma 4** (Google, EUA) | Tamanhos densos pequenos (ex. 12B) | Licença Gemma | Bons modelos pequenos para portáteis e telemóveis. |

Porquê escolher aberto: privacidade (os dados nunca saem da sua máquina), uso offline, nenhuma dependência de um
fornecedor, ajuste fino com os seus próprios dados, e preços por token muito mais baixos em alojamentos de terceiros
(muitas vezes 5 a 30 vezes mais baratos). Custos: precisa do hardware ou de um alojamento, e fica alguns meses atrás da
fronteira.


### 9.4 Preços (preços de tabela das API, USD por milhão de tokens, entrada / saída)

| Modelo | Preço | Tipo |
|---|---|---|
| GPT-6.2 Astra | $8 / $40 | Fechado |
| Claude Opus 5.5 | $4 / $20 | Fechado |
| Gemini 4 Neon | $3 / $15 | Fechado |
| GPT-6.2 Sol | $2 / $10 | Fechado |
| Kimi K3.1 Pro | ~$2 / $10 (reportado) | Pesos abertos |
| Mistral Large 4 | $0.70 / $2.10 | Pesos abertos |
| DeepSeek V4.1 Flash | $0.15 a 0.30 / $0.60 a 1.20 (fora de pico / pico) | Pesos abertos |

As aplicações para o público (ChatGPT, Claude, Gemini) usam antes assinaturas, tipicamente cerca de $20/mês no
nível normal e $100 a $250/mês nos níveis para uso intensivo.

### 9.5 O lado do negócio

- **Anthropic:** avaliada em $965 mil milhões (ronda de maio de 2026). Apresentou um S-1 para entrada em bolsa
  (alterado a 2 de novembro de 2026): receitas de $17,0 mil milhões no 3.º trimestre de 2026. Lidera a despesa das
  empresas em API (estimativas de cerca de 40% a 65%, conforme o inquérito e a medida).
- **OpenAI:** noticiada uma ronda de $11 mil milhões a uma avaliação de cerca de $1,25 biliões (nov. 2026). Receita
  anualizada de cerca de $50 mil milhões, sobretudo assinaturas do ChatGPT; ainda com grandes prejuízos.
- **Google, Meta, Microsoft, Amazon** financiam a IA com lucros existentes e gastam, em conjunto, centenas de milhares
  de milhões por ano em centros de dados. A **NVIDIA** continua a ser o principal fornecedor de hardware de treino.
- **Os laboratórios chineses** competem sobretudo com pesos abertos e preços baixos, apesar dos limites dos EUA à
  exportação das melhores GPU.
- Nota: os números de receitas não são diretamente comparáveis (a Anthropic reporta a revenda na cloud em bruto, a
  OpenAI em líquido).

### 9.6 Conclusões práticas para esta casa

- Para trabalho difícil (programação, análise, documentos longos): um modelo fechado de fronteira, pela sua app ou
  API, continua a dar o melhor resultado por minuto do seu tempo.
- Para material privado (documentos que não enviaria para a internet) ou uso offline: corra um modelo de pesos
  abertos localmente no Mac. Ferramentas de código aberto: **llama.cpp**, **Ollama**, **MLX** (Apple Silicon) e
  **Open WebUI** como interface de chat. Comece com um modelo Qwen ou gpt-oss que caiba em cerca de metade da sua
  RAM a 4 bits.
- As licenças importam se construir algo comercial sobre um modelo aberto: MIT e Apache 2.0 são simples, enquanto as
  licenças da Meta, Kimi e Gemma têm condições.

### Fontes deste retrato

- Datas de lançamento dos modelos: [Opper model release tracker](https://opper.ai/model-releases), [LLM Stats updates](https://llm-stats.com/llm-updates)
- Diferença entre abertos e fechados, e preços: [shattered.io, 5 dez. 2026](https://shattered.io/open-weight-vs-closed-ai-models-27x-cheaper-input-gap-3-to-7-months-dec-5/)
- Tamanhos e licenças dos modelos abertos: [Kingy AI shortlist](https://kingy.ai/news/best-open-weight-ai-models-in-2026-glm-5-2-vs-deepseek-v4-vs-kimi-k2-6-vs-qwen-vs-mistral/), [The New Stack sobre o Muse Spark Open](https://thenewstack.io/meta-muse-spark-open/)
- Receitas e avaliações: [Crypto Briefing](https://cryptobriefing.com/openai-revenue-stalls-anthropic-enterprise-share/), [FourWeekMBA](https://fourweekmba.com/ai-openai-anthropic-both-near-1-25t-only-one-files-revenue/), [SiliconANGLE, 6 nov. 2026](https://siliconangle.com/2026/11/06/openai-reportedly-raises-11b-in-new-funding-at-1-25t-valuation/), [Al Jazeera, 29 mai. 2026](https://www.aljazeera.com/economy/2026/5/29/anthropic-soars-to-965bn-valuation-leapfrogging-openai)
- Preços de hardware (6.2): [Digital Applied buyer guide, jun. 2026](https://www.digitalapplied.com/blog/best-hardware-run-local-ai-models-2026-price-brackets-guide), [Compute Market sobre a escassez de DRAM](https://www.compute-market.com/blog/dram-shortage-2026-gpu-prices-what-to-buy), [OpenClaw DC sobre servidores EPYC usados, ago. 2026](https://openclawdc.com/blog/epyc-server-cpu-inference-moe/), [Tom's Hardware sobre preços Strix Halo](https://www.tomshardware.com/desktops/mini-pcs/corsairs-strix-halo-ai-workstation-300-gets-even-more-expensive-amid-the-rampocalypse-ryzen-ai-max-395-flagship-now-sits-at-usd3-399), [Phoronix sobre o Framework Desktop com Ryzen AI Max+ PRO 495](https://www.phoronix.com/news/Framework-Desktop-Gorgon-Halo)
- Classificações a consultar ao atualizar: [Artificial Analysis](https://artificialanalysis.ai), [LMArena](https://lmarena.ai), [Epoch AI](https://epoch.ai)

---

## 10. Glossário

| Termo | Significado |
|---|---|
| **Parâmetros ativos** | Num modelo MoE, os parâmetros realmente usados por token. Determinam a velocidade e o custo. |
| **Agente** | Um LLM num ciclo que chama ferramentas para atingir um objetivo ao longo de muitos passos. |
| **Modelo base** | Um modelo pré-treinado antes do ajuste por instruções; um autocompletar, não um assistente. |
| **Janela de contexto** | Máximo de tokens (pedido + resposta) a que o modelo consegue atender num pedido. |
| **Destilação** | Treinar um modelo mais pequeno para imitar as respostas de um maior. |
| **Embedding** | O vetor que representa um token (ou um texto inteiro, para pesquisa). |
| **Fine-tuning / LoRA** | Treino adicional com dados específicos; o LoRA treina apenas pequenos adaptadores. |
| **Alucinação** | Resposta confiante, plausível e falsa. |
| **Inferência** | Correr um modelo treinado para produzir uma resposta. |
| **Cache KV** | Chaves e valores guardados dos tokens anteriores, para não serem recalculados a cada passo. |
| **MCP** | Model Context Protocol, uma norma aberta para ligar ferramentas e dados aos modelos. |
| **MoE** | Mixture of Experts (mistura de especialistas): muitas sub-redes, só algumas usadas por token. |
| **Pesos abertos** | Pesos descarregáveis; não é necessariamente código aberto (dados e código muitas vezes retidos). |
| **Parâmetros (pesos)** | Os números aprendidos dentro do modelo. "8B" = 8 mil milhões. |
| **Quantização** | Guardar os pesos em menos bits para poupar memória, com alguma perda de qualidade. |
| **RAG** | Retrieval-Augmented Generation: pesquisar nos seus documentos e colar as partes relevantes no pedido. |
| **Modelo de raciocínio** | Um modelo treinado (com RL) para pensar passo a passo em tokens ocultos antes de responder. |
| **RLHF / DPO** | Treino com as preferências humanas entre respostas. |
| **Prompt de sistema** | Instruções colocadas antes da conversa pela app ou pelo programador. |
| **Temperatura** | O grau de aleatoriedade da amostragem. |
| **Token** | A unidade de texto que o modelo lê e escreve, cerca de 4 caracteres de inglês. |

---

## 11. Para ler mais: pessoas, artigos, podcasts e livros

> 💡 **Em palavras simples.** Uma lista de partida para ir mais fundo, escolhida para mostrar **pontos de vista
> diferentes**: construtores, céticos, investigadores de segurança, economistas e escritores. Nenhum deles tem
> sempre razão, e vários discordam publicamente uns dos outros. Essa discordância é a parte mais útil.

Os títulos de livros, artigos e podcasts ficam no original (a maioria só existe em inglês).

### 11.1 Pessoas a seguir

| Pessoa | Área e perspetiva | Por onde começar |
|---|---|---|
| **Andrej Karpathy** | Construtor (ex-OpenAI, ex-Tesla). O melhor professor de como funcionam os LLM, a partir do zero. | [YouTube: "Intro to Large Language Models" e "Zero to Hero"](https://www.youtube.com/@AndrejKarpathy) |
| **Geoffrey Hinton** | Pioneiro das redes neuronais (Prémio Nobel da Física 2024). Agora alerta para os riscos. | Entrevistas e palestras; a sua [palestra Nobel](https://www.nobelprize.org/prizes/physics/2024/hinton/lecture/) |
| **Yann LeCun** | Pioneiro (Prémio Turing 2018). Defende que os LLM sozinhos *não* chegarão a uma inteligência de nível humano. | Palestras sobre "world models"; [X / Threads @ylecun](https://x.com/ylecun) |
| **Yoshua Bengio** | Pioneiro (Prémio Turing 2018). Lidera trabalho internacional sobre segurança da IA. | [yoshuabengio.org](https://yoshuabengio.org) |
| **Fei-Fei Li** | Visão por computador (ImageNet). IA centrada no ser humano. | Livro *The Worlds I See* (2023) |
| **Demis Hassabis** | Fundador da DeepMind (Prémio Nobel da Química 2024 pelo AlphaFold). IA para a ciência. | Entrevistas; o documentário *The Thinking Game* |
| **Chris Olah** | Interpretabilidade: olhar para dentro dos modelos para ver o que calculam. | [transformer-circuits.pub](https://transformer-circuits.pub) |
| **Melanie Mitchell** | Cientista da complexidade. Cuidadosa e cética sobre "compreensão" e benchmarks. | Livro *Artificial Intelligence: A Guide for Thinking Humans*; [Substack](https://aiguide.substack.com) |
| **Gary Marcus** | Cientista cognitivo. Principal crítico do hype e da fiabilidade dos LLM. | [garymarcus.substack.com](https://garymarcus.substack.com) |
| **Emily M. Bender** | Linguista. Coautora de "Stochastic Parrots"; defende que os LLM modelam a forma, não o significado. | Livro *The AI Con* (2025, com Alex Hanna) |
| **Arvind Narayanan e Sayash Kapoor** | Princeton. Separam o que a IA consegue fazer do que é vendido. | Livro e newsletter [*AI Snake Oil*](https://www.aisnakeoil.com) |
| **Ethan Mollick** | Wharton. Uso prático da IA no trabalho e na educação. | Livro *Co-Intelligence*; [One Useful Thing](https://www.oneusefulthing.org) |
| **Stuart Russell** | Berkeley; coautor do manual de referência de IA. O problema do controlo. | Livro *Human Compatible* |
| **Simon Willison** | Programador independente. Testes práticos e o melhor que se escreve sobre prompt injection. | [simonwillison.net](https://simonwillison.net) |
| **Sebastian Raschka** | Investigador e professor. Resumos técnicos claros de novos modelos. | [Ahead of AI](https://magazine.sebastianraschka.com); livro *Build a Large Language Model (From Scratch)* |
| **Kate Crawford** | Investigadora do custo material e político da IA (trabalho, energia, dados). | Livro *Atlas of AI* |

### 11.2 Artigos que moldaram a área

A maioria é de leitura gratuita. Os técnicos são exigentes; os resumos e as introduções lêem-se bem.

| Ano | Artigo | Porque importa |
|---|---|---|
| 1950 | Alan Turing, ["Computing Machinery and Intelligence"](https://doi.org/10.1093/mind/LIX.236.433) | Pergunta "As máquinas podem pensar?" e propõe o jogo da imitação (o teste de Turing). Muito legível. |
| 1980 | John Searle, ["Minds, Brains, and Programs"](https://doi.org/10.1017/S0140525X00005756) | O "Quarto Chinês": seguir regras para símbolos não é compreender. O argumento clássico por trás de "porque não é inteligente". |
| 1986 | Rumelhart, Hinton e Williams, ["Learning representations by back-propagating errors"](https://doi.org/10.1038/323533a0) | Retropropagação: como as redes neuronais aprendem. |
| 2012 | Krizhevsky, Sutskever e Hinton, "ImageNet Classification with Deep Convolutional Neural Networks" (AlexNet) | O momento em que a aprendizagem profunda ultrapassou tudo o resto. |
| 2017 | Vaswani et al., ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) | O transformer (secção 3). |
| 2019 | Richard Sutton, ["The Bitter Lesson"](http://www.incompleteideas.net/IncIdeas/BitterLesson.html) | Ensaio curto: métodos que escalam com computação vencem a esperteza humana. Dá que pensar. |
| 2019 | François Chollet, ["On the Measure of Intelligence"](https://arxiv.org/abs/1911.01547) | Define inteligência como eficiência a aprender novas capacidades, não capacidade armazenada. O melhor contrapeso ao hype dos benchmarks. |
| 2020 | Kaplan et al., ["Scaling Laws for Neural Language Models"](https://arxiv.org/abs/2001.08361) | Porque é que modelos maiores melhoram de forma previsível. |
| 2020 | Brown et al., ["Language Models are Few-Shot Learners"](https://arxiv.org/abs/2005.14165) (GPT-3) | A escala sozinha produziu capacidades surpreendentes. |
| 2021 | Bender, Gebru et al., ["On the Dangers of Stochastic Parrots"](https://doi.org/10.1145/3442188.3445922) | A visão crítica: custo, enviesamento e texto fluente sem significado. |
| 2022 | Ouyang et al., ["Training language models to follow instructions with human feedback"](https://arxiv.org/abs/2203.02155) (InstructGPT) | A receita RLHF por trás do ChatGPT (secção 4.4). |
| 2022 | Bai et al., ["Constitutional AI"](https://arxiv.org/abs/2212.08073) | Treinar o comportamento a partir de princípios escritos, e não só de avaliações humanas. |
| 2025 | DeepSeek-AI, ["DeepSeek-R1"](https://arxiv.org/abs/2501.12948) | Receita aberta para raciocínio por aprendizagem por reforço (secção 4.5). |

### 11.3 Podcasts e vídeo

| Podcast | Apresentador | Porquê |
|---|---|---|
| [**Hidden Forces**](https://podcasts.apple.com/podcast/id1205359334) | Demetri Kofinas | As forças por trás dos mercados, da tecnologia, da política e da sociedade. Entrevistas longas que põem a IA no seu contexto económico e político. |
| [**Dwarkesh Podcast**](https://www.dwarkesh.com) | Dwarkesh Patel | Entrevistas profundas e bem preparadas com líderes de laboratórios e investigadores. |
| [**Machine Learning Street Talk**](https://www.youtube.com/@MachineLearningStreetTalk) | Tim Scarfe | Técnico e filosófico; muitos céticos e teóricos. |
| [**Latent Space**](https://www.latent.space) | swyx e Alessio Fanelli | Para quem constrói: o que está a funcionar agora. |
| [**Hard Fork**](https://www.nytimes.com/column/hard-fork) | Kevin Roose e Casey Newton | Notícias semanais de tecnologia, fácil de ouvir. |
| [**Your Undivided Attention**](https://www.humanetech.com/podcast) | Center for Humane Technology | O lado social e ético da tecnologia e da IA. |
| [**Lex Fridman Podcast**](https://lexfridman.com/podcast) | Lex Fridman | Conversas muito longas com muitas das pessoas acima. |
| [**3Blue1Brown: Neural networks**](https://www.3blue1brown.com/topics/neural-networks) | Grant Sanderson | A melhor explicação visual das redes neuronais e dos transformers. |

### 11.4 Livros de interesse, incluindo ficção

| Livro | Porque ler num contexto de IA |
|---|---|
| George Orwell, [*1984*](https://pt.wikipedia.org/wiki/Nineteen_Eighty-Four) (1949) | Vigilância, controlo da informação e da própria linguagem. Mais relevante quando as máquinas podem observar, escrever e reescrever em grande escala. Domínio público na UE desde 2021: [texto gratuito (em inglês) no Project Gutenberg Australia](https://gutenberg.net.au/ebooks01/0100021.txt). |
| Aldous Huxley, [*Admirável Mundo Novo*](https://pt.wikipedia.org/wiki/Admir%C3%A1vel_Mundo_Novo) (1932) | O aviso oposto a *1984*: controlo pelo conforto e pela distração, não pelo medo. |
| Isaac Asimov, *Eu, Robô* (1950) | As Três Leis da Robótica e histórias sobre porque é que as regras para máquinas falham de formas inesperadas. |
| Kazuo Ishiguro, *Klara e o Sol* (2021) | Uma companheira artificial vista por dentro. Calmo e comovente. |
| Douglas Hofstadter, *Gödel, Escher, Bach* (1979) | Como o significado e a mente podem surgir de regras simples. Exigente, e um clássico. |
| Shoshana Zuboff, *A Era do Capitalismo de Vigilância* (2019) | Como os dados pessoais se tornaram a matéria-prima da economia tecnológica. |
| Daron Acemoglu e Simon Johnson, *Power and Progress* (2023) | Quem ganha com a nova tecnologia, da história à IA. |
| Brian Christian, *The Alignment Problem* (2020) | Como é difícil fazer a IA fazer o que realmente queremos dizer. Muito legível. |
| Nick Bostrom, *Superinteligência* (2014) | O argumento original sobre o risco a longo prazo. |
| Mustafa Suleyman, *A Próxima Vaga* (2023) | Alguém de dentro da indústria (DeepMind, Microsoft) sobre como conter tecnologia poderosa. |

---

## 12. Atualizações

Esta tradução não é atualizada em separado. A versão em inglês é a de referência: é atualizada primeiro e tem o
registo de alterações completo. Para a versão mais recente, veja <https://github.com/JorgeValente/ai-primer>.

---

## 13. Créditos

- **Autor e editor:** Jorge Neto Valente (WhatsApp: @jorginhovalente)
- **Escrito com:** Claude Opus 5.5 (Anthropic)
- **Tradução:** traduzido do inglês com o Claude Opus 5.5 (tradução automática, ainda não revista por um falante
  nativo). Correções à tradução são bem-vindas.
- **Versão mais recente:** <https://github.com/JorgeValente/ai-primer> (Markdown, PDF e traduções). Se tem uma cópia
  impressa ou em PDF, verifique lá se há atualizações.
- **Erros:** quaisquer erros, simplificações e estimativas (sobretudo preços e velocidades) são da responsabilidade
  do autor. Comentários e correções são muito bem-vindos: aponte o que estiver errado.
- **Licença:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.pt). Partilhe e adapte livremente, com
  crédito ao autor.
