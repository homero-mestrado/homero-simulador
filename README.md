# Simulador Homero — comitê de previsores com filtro de entropia (B3)

Dissertação de mestrado (PPGMC/UESC): *Análise de estratégias de investimentos com suporte de previsões de mercado: um estudo com ações da B3.*

## Estado atual

| Módulo | Arquivo | Situação |
|---|---|---|
| 3. Comitê | `src/homero/comite.py` | ✅ pronto e testado |
| 4. Motor de uma fatia | `src/homero/motor.py` | ✅ pronto, reproduz os cenários A, B e C (30/30) |
| Cenários hipotéticos | `src/homero/cenarios.py` | ✅ gabarito da seção 5.3 |
| 1. Dados (COTAHIST, CDI) | `src/homero/dados.py` | ⏳ |
| 2. Sinais (contrato de entrada) | `src/homero/sinais.py` | ⏳ |
| 5. Carteira | `src/homero/carteira.py` | ⏳ |
| 6. Walk-Forward | `src/homero/walkforward.py` | ⏳ |
| 7. Controles | `src/homero/controles.py` | ⏳ |
| 8. Métricas e testes | `src/homero/metricas.py` | ⏳ |
| 9. Relatórios e painel | `app/painel.py` | ⏳ |

## Contrato de entrada (como cada modelo entrega seus votos)

Um CSV por modelo em `dados/sinais/`, por exemplo `votos_ARIMA.csv`:

```
data,acao,modelo,voto,previsao
2019-01-02,PETR4,ARIMA,1,23.41
```

- `data` = pregão **t** em que o voto foi emitido (após o fechamento de t, usando só dados até t);
- `voto` ∈ {1, 0, -1} para o pregão t+1; `previsao` é opcional.

O simulador nunca chama os modelos: ARIMA (Python), Markov (PHP) e HMM só precisam exportar esse formato.

## Como rodar os testes

```
pip install -e ".[dev]"
pytest
```

Parâmetros fixados antes de rodar: `config/parametros.yaml`.
