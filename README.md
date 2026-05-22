# Análise de Cohort, Retenção e LTV — SaaS

Análise de retenção por cohort mensal de assinantes de um produto SaaS B2C. Responde:

- Qual a curva de retenção média? Estabilizou (boa cohort) ou cai linearmente (problema de produto)?
- O **LTV** justifica o **CAC** assumido pelo marketing?
- Há diferença de churn entre planos `monthly` e `annual`?
- Quais cohorts (mês de aquisição) têm performance anômala — campanha ruim?

## Stack

- Python 3.11, pandas, numpy
- matplotlib, seaborn (heatmap de cohort)
- lifelines (Kaplan-Meier survival curves)

## Como rodar

```bash
pip install -r requirements.txt
python src/gerar_dados.py        # gera 24 meses de assinantes sintéticos
python src/cohort_analysis.py    # roda análise completa e salva gráficos
```

## Métricas calculadas

| Métrica | Definição |
|---------|-----------|
| Retenção mês N | % de usuários da cohort ainda ativos no mês N após aquisição |
| Churn mensal | 1 − retenção(M+1)/retenção(M) |
| LTV | ARPU × (1 / churn) — fórmula clássica de SaaS |
| Payback | CAC / ARPU em meses |

## Decisões de modelagem

- Cohort definida por **mês da primeira cobrança**, não mês de signup (trial gratuito não conta).
- "Ativo no mês N" = teve **qualquer cobrança paga** no mês — não confiamos em login/uso.
- Curvas de sobrevivência via **Kaplan-Meier** lidam corretamente com cohorts truncadas (mês mais recente tem só 1 ponto observado).

## Saídas

- `out/heatmap_cohort.png` — triângulo de retenção colorido
- `out/curva_sobrevivencia.png` — KM por tipo de plano
- `out/ltv_resumo.csv` — LTV/CAC por cohort
