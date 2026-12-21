"""
Service Recommendation with Association Rule Learning
=====================================================

Recommends services to customers of Armut, Turkey's largest online services
platform, based on which services are often bought together.

A "basket" is all services that one customer bought in one month.

Usage:
    python arl_recommender.py --data data/armut_data.csv --service 2_0
"""

import argparse

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

pd.set_option("display.width", 170)
pd.set_option("display.max_columns", None)


def load_data(path):
    df = pd.read_csv(path, parse_dates=["CreateDate"])
    # A ServiceId means a different service in each category, so both are combined.
    df["service"] = df["ServiceId"].astype(str) + "_" + df["CategoryId"].astype(str)
    # Basket = one customer's services in one month
    df["basket_id"] = df["UserId"].astype(str) + "_" + df["CreateDate"].dt.strftime("%Y-%m")
    return df


def basket_matrix(df):
    """Baskets x services table: True if the service is in the basket."""
    return pd.crosstab(df["basket_id"], df["service"]).gt(0)


def find_rules(baskets, min_support=0.01):
    itemsets = apriori(baskets, min_support=min_support, use_colnames=True)
    rules = association_rules(itemsets, num_itemsets=len(baskets), metric="support", min_threshold=min_support)
    return rules.sort_values("lift", ascending=False).reset_index(drop=True)


def recommend(rules, service, n=1):
    """Services from the rules {service} -> {...}, ordered by lift.

    Only rules whose left side is exactly the bought service are used: a rule like
    {service, other} -> {...} needs a second service that the customer may not have.
    """
    recommendations = []
    for _, rule in rules.iterrows():
        if rule["antecedents"] == frozenset([service]):
            for item in rule["consequents"]:
                if item != service and item not in recommendations:
                    recommendations.append(item)
    return recommendations[:n]


def main():
    parser = argparse.ArgumentParser(description="Service recommendation with association rules")
    parser.add_argument("--data", default="data/armut_data.csv", help="Path to the input CSV")
    parser.add_argument("--service", default="2_0", help="Service the customer bought (ServiceId_CategoryId)")
    parser.add_argument("--n", type=int, default=3, help="Number of recommendations")
    parser.add_argument("--min-support", type=float, default=0.01, help="Minimum support of the itemsets")
    args = parser.parse_args()

    df = load_data(args.data)
    baskets = basket_matrix(df)
    print(f"{len(df)} purchases, {baskets.shape[0]} baskets, {baskets.shape[1]} services")

    rules = find_rules(baskets, args.min_support)
    print(f"{len(rules)} rules found. Strongest rules by lift:")
    table = rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(10).copy()
    for col in ["antecedents", "consequents"]:
        table[col] = table[col].apply(lambda items: ", ".join(sorted(items)))
    print(table.round(3).to_string(index=False))

    print(f"\nRecommendations for a customer who bought {args.service}: {recommend(rules, args.service, args.n)}")


if __name__ == "__main__":
    main()
