import pandas as pd

from embedding_service.pipeline.prepare_data import SOURCE_COLUMNS, select_products


def raw_frame() -> pd.DataFrame:
    rows = [
        # product_code, prod_name, detail_desc, type, group, department
        (300, "Strap top", "Jersey top.", "Vest top", "Garment Upper body", "Ladieswear"),
        (300, "Strap top", "Jersey top.", "Vest top", "Garment Upper body", "Ladieswear"),
        (100, " Slim jeans ", "Five-pocket jeans.", "Trousers", "Garment Lower body", "Menswear"),
        (200, "Scarf", None, "Scarf", "Accessories", "Ladieswear"),
        (400, "", "No name.", "Other", "Unknown", "Divided"),
        (500, "Dress", "Short dress.", "Dress", "Garment Full body", "Ladieswear"),
    ]
    return pd.DataFrame(rows, columns=list(SOURCE_COLUMNS))


def test_keeps_one_row_per_product_and_drops_incomplete_rows():
    products = select_products(raw_frame(), max_products=100, seed=1)
    assert list(products["product_id"]) == ["100", "300", "500"]
    assert list(products.columns) == list(SOURCE_COLUMNS.values())


def test_strips_whitespace():
    products = select_products(raw_frame(), max_products=100, seed=1)
    assert products.loc[0, "name"] == "Slim jeans"


def test_sampling_is_seeded_and_sorted():
    first = select_products(raw_frame(), max_products=2, seed=7)
    second = select_products(raw_frame(), max_products=2, seed=7)
    assert len(first) == 2
    assert first.equals(second)
    assert list(first["product_id"]) == sorted(first["product_id"])


def test_result_does_not_depend_on_source_row_order():
    shuffled = raw_frame().sample(frac=1, random_state=3)
    assert select_products(shuffled, 100, 1).equals(select_products(raw_frame(), 100, 1))
