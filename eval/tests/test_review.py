from jev_eval.review import render
from jev_eval.schema import Item, Kind


def test_page_embeds_items_and_escapes_script_close() -> None:
    items = [Item("d:1", Kind.CHOICE, 'state with </script> and "quotes"', "Which?", ("a", "b"), (0.0, 1.0))]
    page = render(items)
    assert page.startswith("<!DOCTYPE html>")
    assert "</script> and" not in page and "<\\/script> and" in page
    assert page.count("</script>") == 1
    assert render(items) == page  # stable digest, so saved marks survive a re-render
