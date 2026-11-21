"""Offer extraction from page markup (no network). Label: unit."""
from app.pricing.web import extract_offers

BOOK_PAGE = """<html><head><script type="application/ld+json">
{"@context":"https://schema.org","@type":"Book","name":"Example Title","isbn":"9780000000002",
 "bookFormat":"https://schema.org/Paperback",
 "offers":{"@type":"Offer","price":"12.50","priceCurrency":"GBP","itemCondition":"https://schema.org/NewCondition",
           "availability":"https://schema.org/InStock"}}
</script></head></html>"""

LIST_SPEC_PAGE = """<script type="application/ld+json">
{"@type":"Product","name":"Shelf","sku":"123.456.78",
 "offers":{"@type":"Offer","priceSpecification":[{"@type":"UnitPriceSpecification","price":55,"priceCurrency":"GBP"}],
           "itemCondition":"https://schema.org/NewCondition","url":"https://example.test/p/123"}}
</script>"""


def test_book_offer_fields_are_taken_verbatim():
    [o] = extract_offers(BOOK_PAGE)
    assert (o.isbn, o.book_format, o.price, o.currency, o.condition) == ("9780000000002", "Paperback", "12.50", "GBP", "NewCondition")


def test_price_specification_list_is_supported():
    # Regression (2026-11-19): a list-valued priceSpecification crashed the parser.
    [o] = extract_offers(LIST_SPEC_PAGE)
    assert (o.price, o.currency, o.sku, o.url) == ("55", "GBP", "123.456.78", "https://example.test/p/123")


def test_page_without_price_yields_no_offer():
    assert extract_offers("<html><title>No price here</title></html>") == []
