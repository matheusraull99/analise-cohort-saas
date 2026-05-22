"""Gera 24 meses de cobranças sintéticas com churn realista."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data"
OUT.mkdir(exist_ok=True)

rng = np.random.default_rng(42)

INICIO = pd.Timestamp("2024-01-01")
N_COHORTS = 24
USERS_POR_COHORT = (rng.normal(800, 150, N_COHORTS).clip(min=300)).astype(int)

# churn baseline: mensal 8%, anual 2.5% (anuais retêm mais)
CHURN_MENSAL = {"monthly": 0.08, "annual": 0.025}
ARPU = {"monthly": 49.0, "annual": 39.0}  # anual sai com desconto


def simular_cohort(coorte_id: int, n_users: int) -> pd.DataFrame:
    inicio = INICIO + pd.DateOffset(months=coorte_id)
    plans = rng.choice(["monthly", "annual"], size=n_users, p=[0.7, 0.3])
    rows = []
    for u, plan in enumerate(plans):
        user_id = f"c{coorte_id:02d}u{u:04d}"
        churn = CHURN_MENSAL[plan]
        # quantos meses sobrevive (geométrica)
        meses_ativo = rng.geometric(churn)
        for m in range(meses_ativo):
            data = inicio + pd.DateOffset(months=m)
            if data > INICIO + pd.DateOffset(months=N_COHORTS):
                break
            rows.append((user_id, plan, coorte_id, data, ARPU[plan]))
    return pd.DataFrame(rows, columns=["user_id", "plan", "cohort_mes", "data_cobranca", "valor"])


def main() -> None:
    dfs = [simular_cohort(i, n) for i, n in enumerate(USERS_POR_COHORT)]
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(OUT / "cobrancas.csv", index=False)
    print(f"Salvo {len(df):,} cobranças em {OUT/'cobrancas.csv'}")
    print(df.head())


if __name__ == "__main__":
    main()
