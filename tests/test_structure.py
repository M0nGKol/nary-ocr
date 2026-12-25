"""nary.structure: layout regions + text lines -> regions in reading order and structured Markdown."""
from nary.page import Page
from nary.structure import attach, clean, fields, grow_tables, main_cluster, markdown, table_cells


def line(i, x0, y0, x1, y1, text, order=None):
    return {"id": i, "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "text": text, "confidence": 0.9,
            "order": i if order is None else order}


def region(label, x0, y0, x1, y1, score=0.8):
    return {"label": label, "box": [x0, y0, x1, y1], "score": score}


def build(lines, regions):
    regs, lines = attach(lines, grow_tables(lines, clean(regions)))
    return regs, lines


def test_clean_merges_a_box_found_twice_and_keeps_other_labels():
    regs = clean([region("paragraph", 0, 0, 100, 50, 0.5), region("paragraph", 5, 5, 95, 40, 0.7),
                  region("heading", 5, 5, 95, 40)])
    assert sorted(r["label"] for r in regs) == ["heading", "paragraph"]
    para = next(r for r in regs if r["label"] == "paragraph")
    assert para["box"] == [0, 0, 100, 50] and para["score"] == 0.7


def test_attach_orders_regions_by_their_first_line_and_places_pictures():
    lines = [line(0, 10, 100, 200, 120, "Title"), line(1, 10, 300, 200, 320, "Body one"),
             line(2, 10, 330, 200, 350, "Body two")]
    regs, lines = build(lines, [region("paragraph", 0, 290, 210, 360), region("title", 0, 90, 210, 130),
                                region("picture", 0, 150, 210, 280)])
    assert [r["label"] for r in regs] == ["title", "picture", "paragraph"]
    assert regs[2]["lines"] == [1, 2] and lines[1]["region"] == 2 and regs[1]["lines"] == []


def test_line_outside_every_region_is_kept():
    lines = [line(0, 10, 10, 100, 30, "In"), line(1, 10, 60, 100, 80, "Out")]
    regs, lines = build(lines, [region("paragraph", 0, 0, 110, 40)])
    assert lines[1]["region"] is None
    assert markdown(lines, regs) == "In\n\nOut"


def test_key_colon_value_lines_become_fields():
    lines = [line(0, 10, 10, 150, 30, "សាខា / Store"), line(1, 300, 10, 400, 30, ": IFL"),
             line(2, 10, 40, 150, 60, "Date"), line(3, 300, 40, 450, 60, ": 22/12/2026")]
    assert fields(lines) == {1: 0, 3: 2}
    regs, lines = build(lines, [region("paragraph", 0, 0, 160, 70)])
    assert markdown(lines, regs) == "**សាខា / Store:** IFL\n**Date:** 22/12/2026"


def test_table_found_around_one_column_grows_to_the_whole_table():
    lines = [line(0, 10, 100, 100, 120, "Item"), line(1, 200, 100, 260, 120, "Price"),
             line(2, 300, 100, 340, 120, "Qty"),
             line(3, 10, 130, 150, 150, "Tea"), line(4, 200, 130, 260, 150, "$3.30"),
             line(5, 300, 130, 340, 150, "1"),
             line(6, 20, 160, 150, 180, "L 25% Normal"),
             line(7, 10, 240, 340, 260, "……………"), line(8, 10, 280, 100, 300, "Thanks")]
    regs, lines = build(lines, [region("table", 190, 95, 270, 155), region("paragraph", 15, 155, 155, 185)])
    table = next(r for r in regs if r["label"] == "table")
    assert table["lines"] == [0, 1, 2, 3, 4, 5, 6]        # not the separator, not "Thanks"
    assert table_cells([x for x in lines if x["region"] == table["id"]]) == [
        ["Item", "Price", "Qty"], ["Tea", "$3.30", "1"], ["L 25% Normal", "", ""]]
    md = markdown(lines, regs)
    assert "| Item | Price | Qty |\n|---|---|---|\n| Tea | $3.30 | 1 |" in md and "……" not in md


def test_amount_goes_under_its_column():
    lines = [line(0, 10, 10, 100, 30, "Item"), line(1, 200, 10, 260, 30, "Price"), line(2, 300, 10, 360, 30, "Total"),
             line(3, 10, 40, 150, 60, "Subtotal"), line(4, 305, 40, 360, 60, "$3.30")]
    assert table_cells(lines)[1] == ["Subtotal", "", "$3.30"]


def test_text_outside_the_document_in_a_photo_is_left_out():
    lines = [line(0, 500, 500, 700, 520, "Receipt text"), line(1, 500, 530, 700, 550, "More text"),
             line(2, 10, 10, 40, 30, "F1"), line(3, 1500, 20, 1530, 40, "F7")]
    regs, lines = build(lines, [region("paragraph", 490, 490, 710, 560), region("header", 1490, 10, 1540, 50, 0.38)])
    assert len(main_cluster(regs, 40)) == 1
    md = markdown(lines, regs)
    assert md == "Receipt text\nMore text"
    assert len(lines) == 4                                 # still in the lines and the JSON


def test_long_line_outside_the_regions_is_kept():
    lines = [line(0, 500, 500, 700, 520, "Receipt text"),
             line(1, 1200, 900, 1800, 920, "a whole sentence the layout detector missed")]
    regs, lines = build(lines, [region("paragraph", 490, 490, 710, 530)])
    assert markdown(lines, regs) == "Receipt text\n\na whole sentence the layout detector missed"


def test_markdown_labels():
    lines = [line(0, 10, 10, 300, 40, "Title"), line(1, 10, 60, 300, 80, "Heading"),
             line(2, 10, 100, 300, 120, "- item one"), line(3, 10, 140, 300, 160, "a caption")]
    regs, lines = build(lines, [region("title", 0, 5, 310, 45), region("heading", 0, 55, 310, 85),
                                region("list_item", 0, 95, 310, 125), region("caption", 0, 135, 310, 165),
                                region("stamp", 320, 100, 420, 200)])
    assert markdown(lines, regs) == "# Title\n\n## Heading\n\n*[stamp]*\n\n- item one\n\n*a caption*"


def test_page_without_regions_is_unchanged():
    lines = [line(0, 10, 10, 100, 30, "one"), line(1, 10, 35, 100, 55, "two"), line(2, 10, 120, 100, 140, "three")]
    page = Page(width=200, height=200, lines=lines)
    assert page.to_markdown() == "one\ntwo\n\nthree" and page.to_dict()["regions"] == []
    regs, lines2 = build(lines, [region("heading", 0, 5, 110, 35), region("paragraph", 0, 30, 110, 145)])
    page2 = Page(width=200, height=200, lines=lines2, regions=regs)
    assert page2.to_text() == page.to_text()               # the text is the same with layout
    assert page2.to_markdown().startswith("## one")


def test_table_takes_a_row_sticking_out_of_its_bottom():
    lines = [line(0, 10, 10, 90, 30, "A"), line(1, 110, 10, 190, 30, "B"),
             line(2, 10, 40, 90, 60, "1"), line(3, 110, 40, 190, 60, "2"),
             line(4, 10, 70, 90, 90, "3"), line(5, 110, 70, 190, 90, "4")]
    regs, lines = build(lines, [region("table", 0, 5, 200, 76)])      # cuts the last row at y = 76
    table = next(r for r in regs if r["label"] == "table")
    assert table["lines"] == [0, 1, 2, 3, 4, 5]


def test_title_just_above_a_table_stays_out_of_it():
    lines = [line(0, 10, 0, 190, 20, "Scores of class 12A"),
             line(1, 10, 28, 90, 48, "Name"), line(2, 110, 28, 190, 48, "Score"),
             line(3, 10, 58, 90, 78, "Dara"), line(4, 110, 58, 190, 78, "9")]
    regs, lines = build(lines, [region("paragraph", 0, -4, 200, 24), region("table", 0, 22, 200, 82)])
    table = next(r for r in regs if r["label"] == "table")
    assert table["lines"] == [1, 2, 3, 4] and any(r["label"] == "paragraph" for r in regs)
