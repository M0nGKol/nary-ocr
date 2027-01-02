"""nary.structure: layout regions + text lines -> regions in reading order and structured Markdown."""
from nary.page import Page
from nary.structure import (LIST_START, attach, clean, fields, grow_tables, main_cluster, mark_lists, markdown,
                            table_cells)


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
        ["Item", "Price", "Qty"], ["Tea\nL 25% Normal", "$3.30", "1"]]      # the option line belongs to its item
    md = markdown(lines, regs)
    assert "| Item | Price | Qty |\n|---|---|---|\n| Tea<br>L 25% Normal | $3.30 | 1 |" in md and "……" not in md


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


def test_merged_cells_are_written_as_html():
    lines = [line(0, 10, 10, 60, 30, "Item"), line(1, 200, 10, 260, 30, "Price"), line(2, 300, 10, 360, 30, "Total"),
             line(3, 10, 40, 90, 60, "Tea <hot>"), line(4, 205, 40, 260, 60, "$1"), line(5, 310, 40, 360, 60, "$1"),
             line(6, 150, 70, 260, 90, "Subtotal"), line(7, 310, 70, 360, 90, "$1")]
    regs, lines = build(lines, [region("table", 0, 0, 370, 100)])
    md = markdown(lines, regs)
    assert md.startswith('<table>\n<tr><th align="left">Item</th>')
    assert '<tr><td colspan="2" align="right">Subtotal</td><td align="right">$1</td></tr>' in md and "Tea &lt;hot&gt;" in md


def test_region_cells_are_used_and_missing_lines_are_left_out():
    lines = [line(0, 10, 10, 60, 30, "a"), line(1, 200, 10, 260, 30, "b"), line(2, 10, 40, 60, 60, "c")]
    regs, lines = build(lines, [region("table", 0, 0, 370, 100)])
    regs[0]["cells"] = [{"row": 0, "col": 0, "rowspan": 1, "colspan": 1, "lines": [0, 2]},
                        {"row": 0, "col": 1, "rowspan": 1, "colspan": 1, "lines": [1, 99]},
                        {"row": 1, "col": 0, "rowspan": 1, "colspan": 1, "lines": []},
                        {"row": 1, "col": 1, "rowspan": 1, "colspan": 1, "lines": []}]
    assert markdown(lines, regs) == "| a c | b |\n|---|---|\n|  |  |"


def test_picture_goes_into_its_own_column():
    lines = [line(0, 10, 10, 100, 30, "left one"), line(1, 10, 300, 100, 320, "left two"),
             line(2, 300, 10, 400, 30, "right one"), line(3, 300, 300, 400, 320, "right two")]
    regs, lines = build(lines, [region("picture", 290, 50, 410, 280)] +
                        [region("paragraph", x, y, x + 110, y + 30) for x in (5, 295) for y in (5, 295)])
    assert [r["label"] for r in regs] == ["paragraph", "paragraph", "paragraph", "picture", "paragraph"]


def test_captions_are_linked_and_saved_images_written():
    from nary.structure import link_captions
    lines = [line(0, 10, 210, 200, 230, "Figure 1", 1), line(1, 60, 100, 120, 120, "axis", 0),
             line(2, 10, 300, 200, 320, "a caption with nothing near it")]
    regs, lines = build(lines, [region("figure", 0, 0, 210, 200), region("caption", 0, 205, 210, 235),
                                region("caption", 0, 295, 210, 325)])
    link_captions(lines, regs)
    fig, cap, far = (next(r for r in regs if r["lines"] == [i]) for i in (1, 0, 2))
    assert fig["caption"] == cap["id"] and cap["caption_of"] == fig["id"] and "caption_of" not in far
    assert markdown(lines, regs) == "axis\n\n*Figure 1*\n\n*a caption with nothing near it*"          # nothing saved: as before
    fig["image"] = "images/figure-1.png"
    assert markdown(lines, regs) == "![figure](images/figure-1.png)\n\n> axis\n\n*Figure 1*\n\n*a caption with nothing near it*"


def test_text_under_a_stamp_belongs_to_the_table():
    lines = [line(0, 10, 10, 60, 30, "a"), line(1, 200, 10, 260, 30, "010401"), line(2, 200, 200, 260, 220, "in the stamp only")]
    regs, lines = build(lines, [region("table", 0, 0, 270, 100), region("stamp", 190, 0, 270, 240)])
    assert next(r for r in regs if r["label"] == "table")["lines"] == [0, 1]
    assert next(r for r in regs if r["label"] == "stamp")["lines"] == [2]


def test_list_start_knows_markers_from_other_text():
    yes = ["១. សន្ទស្សន៍", "១- សំទុះ", "(2) two", "10) ten", "ក. គណនា", "ក-គណនា", "IV- ខ្សែ", "I-(១៥ពិន្ទុ) តើ", "a) one",
           "A. One", "• item", "- item", "① one", "១.", "១៖ ចម្លើយ"]
    no = ["១.៥ លាន", "12-10-2026", "១២-១៣ ធ្នូ", "គ.ជ.ប បាន", "U.S. army", "e-mail", "X-ray", "- ០២៣ ៦២៩ ០៧១៨", "......",
          "-----", "2018 was", "១៥០. ", "កម្ពុជា", "In 2018", ""]
    assert [t for t in yes if not LIST_START.match(t)] == []
    assert [t for t in no if LIST_START.match(t)] == []


def test_paragraph_that_starts_with_a_marker_becomes_a_list_item():
    lines = [line(0, 10, 10, 200, 30, "១. ប្រធាន"), line(1, 10, 60, 200, 80, "២. ចំណុចទីពីរ"),
             line(2, 10, 85, 200, 105, "បន្ត"), line(3, 10, 140, 200, 160, "អត្ថបទធម្មតា")]
    regs, lines = build(lines, [region("heading", 0, 5, 210, 35), region("paragraph", 0, 55, 210, 110),
                                region("paragraph", 0, 135, 210, 165)])
    mark_lists(lines, regs)
    assert [r["label"] for r in regs] == ["heading", "list_item", "paragraph"]
    assert "- ២. ចំណុចទីពីរ បន្ត" in markdown(lines, regs)


def test_a_table_that_runs_into_the_footer_gives_the_line_back():
    from nary.structure import part_footer
    lines = [line(0, 10, 10, 90, 30, "Total"), line(1, 150, 10, 190, 30, "$2"), line(2, 10, 60, 190, 80, "Made by Blue")]
    t, f = part_footer(lines, [region("table", 0, 0, 200, 82), region("footer", 0, 65, 200, 120)])
    assert t["box"] == [0, 0, 200, 60] and f["box"] == [0, 60, 200, 120]
    t, f = part_footer(lines, [region("table", 0, 0, 200, 50), region("footer", 0, 55, 200, 120)])
    assert t["box"][3] == 50 and f["box"][1] == 55


def test_a_receipt_table_that_starts_too_high_and_stops_among_the_totals():
    from nary.structure import fit_tables
    from nary.tables import cells as table_cells
    rows = [[("អតិថិជន: Dara", 20, 160, 0), ("No: A12", 300, 380, 1)], [("Date: 03/01/2026", 20, 200, 0)],
            [("បរិយាយ", 20, 100, 0), ("ចំនួន តំលៃ", 220, 330, 0), ("សរុប", 400, 450, 0)],
            [("Tea", 20, 60, 0), ("1", 230, 240, 0), ("1,500", 285, 330, 0), ("1,500", 400, 450, 0)],
            [("Rice", 20, 60, 0), ("2", 230, 240, 0), ("4,000", 285, 330, 0), ("8,000", 400, 450, 0)],
            [("សរុប", 200, 260, 0), ("9,500", 400, 450, 0)], [("សរុបចុងក្រោយ", 140, 260, 2), ("9,500", 400, 450, 3)]]
    lines = [{"text": t, "polygon": [[a, 30 * k], [b, 30 * k], [b, 30 * k + 20], [a, 30 * k + 20]], "region": r, "confidence": 0.9} for k, row in enumerate(rows) for t, a, b, r in row]
    for i, x in enumerate(lines):
        x["id"] = x["order"] = i

    def regions():
        out = [{"id": k, "label": n, "box": b, "order": k} for k, (n, b) in enumerate([("table", [15, 0, 455, 172]), ("form_value", [300, 0, 380, 20]),
                                                                                         ("form_key", [140, 180, 260, 200]), ("form_value", [400, 180, 450, 200])])]
        for r in out:
            r["lines"] = [x["id"] for x in lines if x["region"] == r["id"]]
        return out
    drawn, before = regions(), [x["region"] for x in lines]
    fit_tables(lines, drawn, grid=lambda r: True)                                    # a drawn grid is left alone
    assert [x["region"] for x in lines] == before and len(drawn) == 4
    rs = regions()
    fit_tables(lines, rs)
    table = rs[0]
    assert [lines[i]["text"] for i in table["lines"]][:2] == ["បរិយាយ", "ចំនួន តំលៃ"] and [r["label"] for r in rs] == ["table", "form_value"]
    assert lines[0]["region"] is None and lines[1]["region"] == 1 and table["box"][1] > 50 and table["box"][3] >= 200
    cells = table_cells([lines[i] for i in table["lines"]])                          # the same cells as any table gets
    got = {(c["row"], c["col"], c["colspan"]): " ".join(lines[i]["text"] for i in c["lines"]) for c in cells}
    assert got[(0, 1, 2)] == "ចំនួន តំលៃ" and got[(1, 1, 1)] == "1" and got[(1, 2, 1)] == "1,500" and got[(2, 3, 1)] == "8,000"
    assert got[(4, 0, 3)] == "សរុបចុងក្រោយ" and got[(4, 3, 1)] == "9,500"


def test_only_the_lines_on_the_paper_are_told():
    import numpy as np

    from nary.tables import drawn
    g = np.full((200, 400), 255, np.uint8)
    lines = [{"id": k, "text": "x", "polygon": [[20, 20 + 40 * k], [120, 20 + 40 * k], [120, 40 + 40 * k], [20, 40 + 40 * k]]} for k in range(4)]
    cells = [{"row": k, "col": 0, "rowspan": 1, "colspan": 1, "lines": [k]} for k in range(4)]
    g[50, 10:390] = 0
    for x in range(10, 390, 6):
        g[89:91, x:x + 2] = 0
    assert drawn(cells, lines, [10, 10, 390, 180], g) == {"columns": False, "under": {0: "line", 1: "dots"}}
