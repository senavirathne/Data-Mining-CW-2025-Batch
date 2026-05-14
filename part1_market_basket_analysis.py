from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder


DATA_FILE = Path("Online Retail.xlsx")
OUTPUT_DIR = Path("part1_outputs")

MIN_CONFIDENCE = 0.30
MIN_LIFT = 1.20
FINAL_SUPPORT = 0.01
MAX_ITEMSET_LENGTH = 3
SUPPORT_CANDIDATES = [0.02, 0.015, 0.01, 0.0075, 0.005]

NON_PRODUCT_DESCRIPTIONS = {
    "POSTAGE",
    "DOTCOM POSTAGE",
    "MANUAL",
    "CARRIAGE",
    "NEXT DAY CARRIAGE",
    "BANK CHARGES",
    "AMAZON FEE",
    "SAMPLES",
    "PADS TO MATCH ALL CUSHIONS",
    "ADJUST BAD DEBT",
    "CRUK COMMISSION",
    "DISCOUNT",
}

CLIENT_RULES = [
    ("REGENCY TEA PLATE GREEN", "REGENCY TEA PLATE ROSES"),
    ("POPPY'S PLAYHOUSE BEDROOM", "POPPY'S PLAYHOUSE KITCHEN"),
    ("SET/6 RED SPOTTY PAPER CUPS", "SET/6 RED SPOTTY PAPER PLATES"),
    ("PINK REGENCY TEACUP AND SAUCER", "GREEN REGENCY TEACUP AND SAUCER"),
    ("GARDENERS KNEELING PAD CUP OF TEA", "GARDENERS KNEELING PAD KEEP CALM"),
    ("WOODEN PICTURE FRAME WHITE FINISH", "WOODEN FRAME ANTIQUE WHITE"),
    ("ALARM CLOCK BAKELIKE GREEN", "ALARM CLOCK BAKELIKE RED"),
    ("JUMBO BAG PINK POLKADOT", "JUMBO BAG RED RETROSPOT"),
    ("LUNCH BAG PINK POLKADOT", "LUNCH BAG RED RETROSPOT"),
    ("PACK OF 60 PINK PAISLEY CAKE CASES", "PACK OF 72 RETROSPOT CAKE CASES"),
]


@dataclass
class MarketBasketAnalysisResult:
    stats: dict[str, object]
    threshold_summary: pd.DataFrame
    final_itemsets: pd.DataFrame
    final_rules_all: pd.DataFrame
    final_rules_interesting: pd.DataFrame
    enriched_rules: pd.DataFrame
    selected_rules: pd.DataFrame
    top_items: pd.DataFrame
    transaction_count: int
    load_elapsed: float
    encode_elapsed: float


def fmt_itemset(itemset: frozenset[str]) -> str:
    return "; ".join(sorted(itemset))


def clean_online_retail(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    df = raw.copy()
    df["InvoiceNo_str"] = df["InvoiceNo"].astype(str)
    df["Description_clean"] = df["Description"].astype("string").str.strip().str.upper()

    is_cancelled = df["InvoiceNo_str"].str.startswith("C")
    missing_description = df["Description_clean"].isna()
    non_positive_quantity = df["Quantity"] <= 0
    non_positive_price = df["UnitPrice"] <= 0
    non_product = df["Description_clean"].isin(NON_PRODUCT_DESCRIPTIONS)

    cleaned = df[
        ~is_cancelled
        & ~missing_description
        & ~non_positive_quantity
        & ~non_positive_price
        & ~non_product
    ].copy()
    cleaned["LineValue"] = cleaned["Quantity"] * cleaned["UnitPrice"]

    basket_sizes = cleaned.groupby("InvoiceNo_str")["Description_clean"].nunique()
    stats = {
        "raw_rows": len(raw),
        "raw_invoices": raw["InvoiceNo"].nunique(),
        "cancelled_rows": int(is_cancelled.sum()),
        "missing_description_rows": int(missing_description.sum()),
        "non_positive_quantity_rows": int(non_positive_quantity.sum()),
        "non_positive_price_rows": int(non_positive_price.sum()),
        "non_product_rows": int(non_product.sum()),
        "clean_rows": len(cleaned),
        "clean_invoices": cleaned["InvoiceNo_str"].nunique(),
        "clean_items": cleaned["Description_clean"].nunique(),
        "clean_customers": cleaned["CustomerID"].nunique(dropna=True),
        "clean_countries": cleaned["Country"].nunique(),
        "period_start": cleaned["InvoiceDate"].min(),
        "period_end": cleaned["InvoiceDate"].max(),
        "single_item_invoices": int((basket_sizes == 1).sum()),
        "multi_item_invoices": int((basket_sizes >= 2).sum()),
        "mean_basket_size": float(basket_sizes.mean()),
        "median_basket_size": float(basket_sizes.median()),
        "max_basket_size": int(basket_sizes.max()),
    }
    return cleaned, stats


def make_transactions(cleaned: pd.DataFrame) -> list[list[str]]:
    return (
        cleaned.groupby("InvoiceNo_str")["Description_clean"]
        .apply(lambda values: sorted(set(values)))
        .tolist()
    )


def encode_transactions(transactions: list[list[str]]) -> pd.DataFrame:
    encoder = TransactionEncoder()
    encoded = encoder.fit(transactions).transform(transactions, sparse=True)
    return pd.DataFrame.sparse.from_spmatrix(encoded, columns=encoder.columns_)


def mine_rules(
    basket: pd.DataFrame,
    min_support: float,
    min_confidence: float,
    min_lift: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    start = time.perf_counter()
    itemsets = fpgrowth(
        basket,
        min_support=min_support,
        use_colnames=True,
        max_len=MAX_ITEMSET_LENGTH,
    )
    itemsets["length"] = itemsets["itemsets"].apply(len)
    if itemsets.empty:
        rules_all = pd.DataFrame()
        rules_interesting = pd.DataFrame()
    else:
        rules_all = association_rules(
            itemsets,
            metric="confidence",
            min_threshold=min_confidence,
        )
        rules_interesting = rules_all[
            (rules_all["lift"] >= min_lift)
            & (rules_all["antecedents"].apply(len) <= 2)
            & (rules_all["consequents"].apply(len) == 1)
        ].copy()
    elapsed = time.perf_counter() - start
    return itemsets, rules_all, rules_interesting, elapsed


def enrich_rules(rules: pd.DataFrame, transaction_count: int) -> pd.DataFrame:
    if rules.empty:
        return rules.copy()

    enriched = rules.copy()
    enriched["antecedent"] = enriched["antecedents"].apply(fmt_itemset)
    enriched["consequent"] = enriched["consequents"].apply(fmt_itemset)
    enriched["support_count"] = (enriched["support"] * transaction_count).round().astype(int)
    enriched["antecedent_count"] = (
        enriched["antecedent support"] * transaction_count
    ).round().astype(int)
    enriched["consequent_count"] = (
        enriched["consequent support"] * transaction_count
    ).round().astype(int)
    return enriched.sort_values(
        ["lift", "confidence", "support"], ascending=[False, False, False]
    )


def selected_client_rules(enriched_rules: pd.DataFrame) -> pd.DataFrame:
    selected_rows = []
    for antecedent, consequent in CLIENT_RULES:
        match = enriched_rules[
            (enriched_rules["antecedent"] == antecedent)
            & (enriched_rules["consequent"] == consequent)
        ]
        if not match.empty:
            selected_rows.append(match.iloc[0])

    if not selected_rows:
        return enriched_rules.head(10)
    return pd.DataFrame(selected_rows)


def top_item_table(cleaned: pd.DataFrame, n: int = 12) -> pd.DataFrame:
    top_items = (
        cleaned.groupby("Description_clean")
        .agg(
            invoice_count=("InvoiceNo_str", "nunique"),
            quantity=("Quantity", "sum"),
            sales_value=("LineValue", "sum"),
        )
        .sort_values("invoice_count", ascending=False)
        .head(n)
        .reset_index()
        .rename(columns={"Description_clean": "item"})
    )
    return top_items


def analyze_data_file(data_file: Path = DATA_FILE) -> MarketBasketAnalysisResult:
    load_start = time.perf_counter()
    raw = pd.read_excel(data_file)
    load_elapsed = time.perf_counter() - load_start

    cleaned, stats = clean_online_retail(raw)
    transactions = make_transactions(cleaned)

    encode_start = time.perf_counter()
    basket = encode_transactions(transactions)
    encode_elapsed = time.perf_counter() - encode_start

    threshold_records = []
    final_itemsets = pd.DataFrame()
    final_rules_all = pd.DataFrame()
    final_rules_interesting = pd.DataFrame()

    for support in SUPPORT_CANDIDATES:
        itemsets, rules_all, rules_interesting, elapsed = mine_rules(
            basket=basket,
            min_support=support,
            min_confidence=MIN_CONFIDENCE,
            min_lift=MIN_LIFT,
        )
        threshold_records.append(
            {
                "min_support": support,
                "frequent_itemsets": len(itemsets),
                "confidence_rules": len(rules_all),
                "interesting_rules": len(rules_interesting),
                "elapsed_seconds": elapsed,
            }
        )
        if support == FINAL_SUPPORT:
            final_itemsets = itemsets.copy()
            final_rules_all = rules_all.copy()
            final_rules_interesting = rules_interesting.copy()

    threshold_summary = pd.DataFrame(threshold_records)
    enriched_rules = enrich_rules(final_rules_interesting, len(transactions))
    selected_rules = selected_client_rules(enriched_rules)
    top_items = top_item_table(cleaned)

    return MarketBasketAnalysisResult(
        stats=stats,
        threshold_summary=threshold_summary,
        final_itemsets=final_itemsets,
        final_rules_all=final_rules_all,
        final_rules_interesting=final_rules_interesting,
        enriched_rules=enriched_rules,
        selected_rules=selected_rules,
        top_items=top_items,
        transaction_count=len(transactions),
        load_elapsed=load_elapsed,
        encode_elapsed=encode_elapsed,
    )


def write_analysis_csv_outputs(
    result: MarketBasketAnalysisResult,
    output_dir: Path = OUTPUT_DIR,
) -> None:
    output_dir.mkdir(exist_ok=True)

    final_itemsets_out = result.final_itemsets.copy()
    final_itemsets_out["itemsets"] = final_itemsets_out["itemsets"].apply(fmt_itemset)
    final_itemsets_out["support_count"] = (
        final_itemsets_out["support"] * result.transaction_count
    ).round().astype(int)
    final_itemsets_out = final_itemsets_out.sort_values(
        ["length", "support"], ascending=[True, False]
    )

    rules_out_columns = [
        "antecedent",
        "consequent",
        "support_count",
        "support",
        "confidence",
        "lift",
        "leverage",
        "conviction",
        "antecedent_count",
        "consequent_count",
    ]
    result.enriched_rules[rules_out_columns].to_csv(output_dir / "final_rules.csv", index=False)
    result.selected_rules[rules_out_columns].to_csv(output_dir / "selected_rules.csv", index=False)
    final_itemsets_out.to_csv(output_dir / "frequent_itemsets.csv", index=False)
    result.threshold_summary.to_csv(output_dir / "threshold_summary.csv", index=False)
    result.top_items.to_csv(output_dir / "top_items.csv", index=False)


def main() -> None:
    result = analyze_data_file(DATA_FILE)
    write_analysis_csv_outputs(result, OUTPUT_DIR)

    print("Part 1 Market Basket Analysis complete.")
    print(f"Transactions: {result.transaction_count:,}")
    print(f"Final frequent itemsets: {len(result.final_itemsets):,}")
    print(f"Final interesting rules: {len(result.enriched_rules):,}")
    print(f"Outputs written to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
