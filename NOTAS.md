# Notas de erick-alexsandro

- Por conta de ter sido feito a troca da utilização da API da Jev para utilizarmos a OpenJev de forma gratuita de local, a mesma começou a consumir ~90s por redação. Devido a isso, foi aumentado de 120s para 300s o timeout do evaluate.py

- Começo a usar a api https://github.com/razorback16/openjev no lugar da local, diminuindo a duração de tempo até uma resposta. Esta api possui 100M de tokens para utilização do systemone. Devido a isso, o timeout diminuiu para 180 para seguir mantendo um bom espaço de tempo para a IA.

- Mudanças no código desde o último commit (não commitado):
  - evaluate.py: ENDPOINT e MODELO agora leem das variáveis de ambiente JEV_ENDPOINT e JEV_MODEL, com defaults https://api.codiv.ai/v1/systemone e openjev-latest. Assim dá para trocar de provedor sem editar o código.
  - evaluate.py: timeout padrão passou de 120s para 180s.
  - evaluate.py: cada linha do cache agora grava modelo, endpoint e resposta_modelo para rastrear de qual provedor veio cada resultado.
  - compare.py: aborta com mensagem de erro se o cache contiver resultados de mais de um provedor (mesmo modelo/endpoint), evitando comparações silenciosas entre provedores diferentes.
  - .env.example e SETUP.md documentam as novas variáveis JEV_ENDPOINT e JEV_MODEL como opcionais.


  [filtro] 90 registros do cache ignorados (fora de sample-mini.jsonl); use --todos para inclui-los
10 redacoes avaliadas

--- argmax (nota ENEM) ---
                          n     QWK      MAE     vies    exata      adj       r
c1                       10   0.162     56.0    -40.0    20.0%    60.0%   0.254
c2                       10   0.490     40.0     +8.0    20.0%    90.0%   0.625
c3                       10   0.317     48.0    +40.0    20.0%    70.0%   0.785
c4                       10   0.535     24.0     +0.0    60.0%    90.0%   0.682
c5                       10   0.696     40.0    +32.0    30.0%    80.0%   0.783
TOTAL                    10   0.653    152.0    +40.0     0.0%    30.0%   0.842

--- valor esperado ---
                          n     QWK      MAE     vies    exata      adj       r
c1                       10   0.162     55.0    -34.2    20.0%    60.0%   0.207
c2                       10   0.530     35.8     +4.9    40.0%    90.0%   0.734
c3                       10   0.317     47.1    +38.8    20.0%    70.0%   0.816
c4                       10   0.400     30.3     +3.5    60.0%    80.0%   0.638
c5                       10   0.727     45.8    +30.9    20.0%    80.0%   0.793
TOTAL                    10   0.615    156.8    +43.9    10.0%    20.0%   0.807

--- baseline constante (sempre 600, moda do split de teste) ---
                          n     QWK      MAE     vies    exata      adj       r
TOTAL baseline           10   0.000    240.0    +16.0     0.0%    20.0%    n/a

O Jev so e util se superar essa baseline em MAE e QWK.

--- efeito de remover o vies medio (calibracao simples) ---
          QWK antes  QWK depois  MAE antes  MAE depois
c1            0.162       0.160       55.0        40.5
c2            0.530       0.414       35.8        35.8
c3            0.317       0.459       47.1        32.3
c4            0.400       0.400       30.3        29.6
c5            0.727       0.800       45.8        33.9
TOTAL         0.615       0.616      156.8       148.4
Ganho grande aqui = as ancoras da rubrica estao deslocadas; ajuste-as em rubric.json.

--- limiar de confianca: qualidade do que fica automatizado ---
 limiar  automat.  revisao   QWK auto  MAE auto
   0.00      100%       0%      0.426      42.8
   0.50       96%       4%      0.445      41.7
   0.60       84%      16%      0.383      43.7  <- rubric.json
   0.65       76%      24%      0.385      41.3
   0.70       56%      44%      0.451      41.3
   0.80       26%      74%      0.667      34.6
Um limiar so compensa se o QWK automatizado superar o da linha 0.00.

confianca media: 0.71 | 8/50 decisoes abaixo de 0.60 (candidatas a revisao humana)

## Etapa 6 — sua rubrica (erick-alexsandro)

### O que eu mudei
Reescrevi as âncoras de C3 (seleção e organização de argumentos), trocando adjetivos vagos ("domínio mediano", "bom domínio") por critérios contáveis e verificáveis no texto da redação: número de argumentos desenvolvidos e presença de evidência concreta (dado, fato, exemplo nomeado). Incluí instrução de contagem no campo `instructions`. Mudei `limiar_confianca` de 0,60 para 0,70. Não alterei C1, C2, C4, C5 nem o pipeline (`evaluate.py`, `compare.py`, `sample.py` intocados).

### Por quê
Na etapa 5, a matriz de confusão de C3 mostrou o Jev pondo 85 de 100 redações no nível 4 (níveis usados: {2: 1, 3: 13, 4: 85, 5: 1}) — redação nota 0 e redação nota 200 recebem o mesmo nível. Isso não é viés, é falta de discriminação: âncoras adjetivas não dão ao modelo nada verificável para decidir entre níveis vizinhos. A confiança média de C3 (0,84) é a mais alta das cinco competências: ele está confiante no erro, o pior caso possível. O limiar 0,60 do `rubric.json` de partida produz QWK 0,335, pior que não filtrar (0,349); o ganho real começa em 0,70 (QWK 0,426).

### Hipótese (escrita antes de rodar)
Espero que C3 passe a usar pelo menos 3 níveis distintos nas 10 redações de `sample-mini.jsonl` (antes: {3: 3, 4: 7}) e que o viés de C3 caia de +38,8. Não espero mudança grande no QWK geral com só 10 redações: o próprio cache de referência dá 0,495 em 100 redações vs 0,615 nessas 10 com a mesma rubrica — diferença de amostra pequena.

### Resultado (10 redações de sample-mini.jsonl, open-jev via api.codiv.ai)
| | QWK antes | QWK depois | viés antes | viés depois |
|---|---|---|---|---|
| C3 | 0,317 | 0,198 | +38,8 | +47,4 |
| TOTAL | 0,615 | 0,591 | +43,9 | +116,6 |

Distribuição de níveis em C3 (`indice_argmax`):
- antes: {3: 3, 4: 7}
- depois: {3: 2, 4: 7, 5: 1}

Limiar de confiança com a nova rubrica: confiança média 0,50; 43/50 decisões abaixo de 0,60. Com limiar 0,70, só 14% das decisões seriam automatizadas com QWK 0,319 — abaixo da linha sem filtro (0,501).

### O que eu NÃO posso concluir
Com 10 redações, QWK 0,615 → 0,591 no total está dentro do ruído de amostra (a mesma rubrica v1 dá 0,495 em 100 redações e 0,615 nessas 10). Não dá para afirmar que a rubrica nova piorou nem melhorou de verdade.

A mudança de C3 para âncoras contáveis não resolveu a discriminação nessas 10: 7 de 10 continuam no nível 4. O nível 5 passou a ser usado uma vez. Não é evidência suficiente para adotar ou descartar as âncoras contáveis.

O `limiar_confianca: 0,70` não se sustentou nos dados: confiança média 0,50 e QWK automatizado abaixo da linha sem filtro. Assim como a etapa 5 reprovou o palpite de 0,60, estes dados reprovam o de 0,70 para esta rubrica. Qual limiar funciona aqui precisa de mais redações.