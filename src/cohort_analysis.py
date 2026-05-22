"""Cohort heatmap + Kaplan-Meier + LTV/CAC."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import KaplanMeierFitter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "cobrancas.csv"
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)


def carregar() -> pd.DataFrame:
    df = pd.read_csv(DATA, parse_dates=["data_cobranca"])
    df["mes_ativo"] = df["data_cobranca"].dt.to_period("M")
    df["cohort_period"] = df.groupby("user_id")["mes_ativo"].transform("min")
    df["periodo_n"] = (df["mes_ativo"] - df["cohort_period"]).apply(lambda x: x.n)
    return df


def cohort_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    cohort_size = df.groupby("cohort_period")["user_id"].nunique()
    matrix = (
        df.groupby(["cohort_period", "periodo_n"])["user_id"]
        .nunique()
        .unstack()
        .divide(cohort_size, axis=0)
    )
    plt.figure(figsize=(14, 8))
    sns.heatmap(matrix, annot=True, fmt=".0%", cmap="YlGnBu", vmin=0, vmax=1, cbar=False)
    plt.title("Retenção por cohort (% de usuários ativos no mês N)")
    plt.ylabel("Cohort (mês de aquisição)")
    plt.xlabel("Meses desde aquisição")
    plt.tight_layout()
    plt.savefig(OUT / "heatmap_cohort.png", dpi=120)
    plt.close()
    return matrix


def survival(df: pd.DataFrame) -> None:
    user_plan = df.groupby("user_id")["plan"].first()
    user_dur = df.groupby("user_id")["periodo_n"].max() + 1
    user_obs = pd.Series(1, index=user_dur.index)  # todos "morreram" (simulação completa)

    plt.figure(figsize=(9, 5))
    kmf = KaplanMeierFitter()
    for plan in ["monthly", "annual"]:
        mask = user_plan == plan
        kmf.fit(user_dur[mask], user_obs[mask], label=plan)
        kmf.plot_survival_function()
    plt.title("Curva de sobrevivência por tipo de plano (Kaplan-Meier)")
    plt.xlabel("Meses desde aquisição")
    plt.ylabel("P(ainda assinante)")
    plt.tight_layout()
    plt.savefig(OUT / "curva_sobrevivencia.png", dpi=120)
    plt.close()


def ltv(df: pd.DataFrame, cac: float = 80.0) -> pd.DataFrame:
    arpu = df.groupby("plan")["valor"].mean()
    user_plan = df.groupby("user_id")["plan"].first()
    user_dur = df.groupby("user_id")["periodo_n"].max() + 1
    churn = 1 / user_dur.groupby(user_plan).mean()
    ltv_serie = arpu / churn
    out = pd.DataFrame({"arpu": arpu, "churn_mensal": churn, "ltv": ltv_serie})
    out["ltv_cac"] = out["ltv"] / cac
    out.to_csv(OUT / "ltv_resumo.csv")
    print(out.round(2))
    return out


def main() -> None:
    df = carregar()
    print(f"Carregadas {len(df):,} cobranças de {df['user_id'].nunique():,} usuários")
    cohort_heatmap(df)
    survival(df)
    ltv(df)
    print(f"\nGráficos e CSV salvos em {OUT}")


if __name__ == "__main__":
    main()
