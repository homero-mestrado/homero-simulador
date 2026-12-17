# Simulador Homero — comitê de previsores com filtro de entropia (B3)

Dissertação de mestrado (PPGMC/UESC): *Análise de estratégias de investimentos com suporte de previsões de mercado: um estudo com ações da B3.*

## Como usar

Dois cliques em **Iniciar Simulador.bat**. O menu:

| Opção | O que faz |
|---|---|
| 1 | Cenários A, B e C da qualificação: simulador × gabarito (deve dar 30 de 30) |
| 2 | Todos os testes automáticos |
| 3 | Prepara os dados: lê o COTAHIST, confere a cobertura, baixa o CDI, lista saltos de preço |
| 4 | Confere os eventos societários com o Yahoo Finance |
| 5 | ARIMA: teste-piloto (2 ações, 2018) |
| 6 | ARIMA: rodada completa (47 ações, 2018–2024; retomável). Se já estiver completa, só refaz o arquivo de votos |
| M | Markov: votos de 1ª ordem (CMTD1) e 2ª ordem (CMTD2), 47 ações, 2018–2024 (poucos minutos) |
| P | LSTM: teste-piloto (WEGE3 × 2021) — mede o tempo e instala o TensorFlow na primeira vez |
| L | LSTM: votos, 47 ações, 2018–2024 (horas só com CPU; retomável) |
| 7 | Simulação completa com os votos reais → relatório HTML no navegador |
| 8 | Simulação DEMONSTRAÇÃO: ARIMA real + modelos que faltam com votos aleatórios |

A opção 7 leva cerca de 15 minutos (veto aleatório com 200 sorteios na E1 e 20 nas demais, e a
sensibilidade de custos e execução). Ela gera os relatórios em `resultados/` e atualiza o site em `docs/`.

## Fluxo

```
COTAHIST + eventos.csv + CDI ──► dados.py (preços ajustados, calendário único)
                                     │
ARIMA (Python) ─┐                    │
Markov (Python)─┼─► dados/sinais/votos_<MODELO>.csv ──► sinais.py (comitê em lote: H e veto)
LSTM (Python) ──┘                                            │
                                                             ▼
                         motor.py (E1–E10 e B&H numa fatia: abertura t+1, custos, CDI, alvo/stop)
                                                             │
                         carteira.py (5 grupos, pesos iguais, simulação contínua sem venda na
                                      virada do ano, saídas da bolsa → CDI e repasse, Walk-Forward do k)
                                                             │
                         metricas.py, controles.py, testes.py (Sharpe, MDD, CVaR, veto aleatório,
                         exposição equivalente, Ledoit-Wolf, McNemar) ──► relatórios HTML e site (docs/)
```

## Contrato de entrada (como cada modelo entrega seus votos)

Um CSV por modelo em `dados/sinais/`, por exemplo `votos_ARIMA.csv`:

```
data,acao,modelo,voto
2019-01-02,PETR4,ARIMA,1
```

- `data` = pregão **t** em que o voto foi emitido (após o fechamento de t, usando só dados até t);
- `voto` ∈ {1, 0, -1} para o pregão t+1.

O simulador nunca chama os modelos: ARIMA (Python), Markov (PHP) e LSTM (Python) só precisam gravar esse formato.

## Estado

| Módulo | Arquivo | Situação |
|---|---|---|
| 1. Dados (COTAHIST, CDI, eventos) | `src/homero/dados.py` | ✅ 48 eventos confirmados |
| 2. Sinais e comitê em lote | `src/homero/sinais.py` | ✅ igual ao comitê unitário nas 81 combinações |
| 3. Comitê | `src/homero/comite.py` | ✅ |
| 4. Motor de uma fatia | `src/homero/motor.py` | ✅ cenários A, B, C: 30/30 |
| 5–6. Carteira e Walk-Forward | `src/homero/carteira.py` | ✅ simulação contínua (sem venda na virada do ano) |
| 7. Controles | `src/homero/controles.py` | ✅ B&H, CDI, exposição fixa e equivalente, veto aleatório |
| 8. Métricas e testes | `src/homero/metricas.py`, `src/homero/testes.py`, `src/homero/ingenuos.py` | ✅ H2 Ledoit-Wolf (assintótico e bootstrap estudentizado em blocos 5/10/20); H1 McNemar e Pesaran-Timmermann (usuais e por bootstrap de dias em blocos de 10); preditores ingênuos (sempre alta, persistência, maioria 12 meses) em H1 e como sinal da E1 |
| Votos ARIMA | `gerar_votos_arima.py` + `adaptadores/arima/` | ✅ |
| Votos Markov 1ª e 2ª ordem | `gerar_votos_markov.py` + `adaptadores/markov/` | ✅ reprodução do `actionSegundaordem` (simplex conferido com a biblioteca PHP) |
| Votos LSTM | `gerar_votos_lstm.py` + `adaptadores/lstm/` | ✅ reprodução do `lstm_meses.py` (treino 12 meses, blocos de 30 pregões, look_back 5, voto de t entra em t+1) |
| Site (interface web) | `src/homero/interface.py` → `docs/index.html` | ✅ GitHub Pages |

Universo: 47 ações (lista de Queiroz e Torres, 2024). VALE3, CSAN3 e PETR4 (50 na lista de referência) aguardam decisão.
Parâmetros fixados antes de rodar: `config/parametros.yaml`.

## Simulação contínua (06/12/2026)

Nada é vendido na virada do ano: posição, caixa e ordem pendente de cada ação passam para o ano seguinte.
Ação que sai da bolsa é vendida no último fechamento, o dinheiro rende CDI até 31/12 e é repartido entre as
ações restantes do grupo (ou do portfólio) no 1º pregão do ano seguinte. Resultado anual = patrimônio em 31/12
contra o de 31/12 do ano anterior. O relatório `resultados_anuais_*.html` traz a carteira total, os 3
portfólios aleatórios (semente em `config/parametros.yaml`) e cada ação, por ano, acumulado e anualizado,
e os custos (ordens, R$, % do patrimônio, bruto × líquido).
