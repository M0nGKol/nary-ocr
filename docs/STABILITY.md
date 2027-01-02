# The same photo must give the same table

A person who photographs a receipt twice expects the same result twice. Nary v1.0.0 did not give that: its rules for
tables without drawn lines made hard yes/no choices on single text boxes, so a box that came out a little taller or
wider in one photo changed the rows or columns of the whole table. This page says how that is measured and where it
stands. The changes are listed in CHANGELOG.md ("Unreleased").

## The fixed test

Every page is read as it is and again after small changes a person would not notice: turned by 1.2 or 2 degrees, 10%
smaller, 12% darker, saved as JPEG at quality 60, and cut by 1.2% at every side. Two questions are asked:

- **Is it right?** Where the true cells are known: the share of table rows that come out whole, with every text in its
  own column ("rows right"), and of tables with every row right ("tables right").
- **Is it the same?** The reading of the changed photo against the reading of the unchanged one: the same number of rows
  and columns ("same shape"), and the share of pairs of texts that are in the same row, or column, in both.

Pages (kept private; the drawn ones are validation pages, the real Khmer ones are never training data):

| Set | Pages | Readings | Truth |
|---|---|---|---|
| Drawn receipts, invoices and other tables (validation pages of the rendered sets) | 135 | 405 (2 changes each) | cells from the renderer |
| CORD validation, Indonesian receipt photos (CC BY 4.0) | 100 | 300 (2 changes each) | goods rows and their columns from CORD's labels |
| Real Khmer dev pages and one receipt photo | 54 | 378 (6 changes each) | none: only "is it the same?" |

A second, fast test feeds the table rules with the true text boxes (no models) and damages the boxes as a detector does:
turned, on curled paper, shaken, too tall, too wide, two cells in one box. 404 tables, six kinds of damage alone and all
together, a few minutes.

## Results (2 January 2027, v1.0.0 against the changes; same models)

With the models (detector, layout, reader):

| Pages | Measure | v1.0.0 | Now |
|---|---|---|---|
| 58 drawn receipts | rows right, unchanged photo | 65.4% | 70.0% |
| | tables right | 63.8% | 70.7% |
| | same shape after a small change | 78.9% | 83.3% |
| 58 drawn invoices | rows right | 69.9% | 72.6% |
| | same shape | 77.6% | 77.6% |
| 19 other drawn tables (damaged pages) | rows right | 49.6% | 49.6% |
| | same shape | 52.6% | 50.0% |
| 100 CORD receipt photos | rows right | 7.7% | 7.7% |
| | same shape | 53.8% | 53.2% |
| 16 real Khmer pages with a table (91 changed readings) | same shape | 60.4% | 65.9% |
| | same rows / same columns (pair F1) | 91.7 / 91.2 | 93.4 / 93.5 |
| One Khmer receipt photo with dotted rules, 7 readings | goods rows right | 8 of 28 | 25 of 28 |
| | different table shapes | 5 | 3 |

No reading failed in either run (1,098 each, with 5 more drawn pages that have no table). Reading time is unchanged (six pages: 31.4 s before, 30.8 s now, one thread).

The rules alone, on true text boxes (rows right):

| Tables | As they are | Curled paper | Two cells in one box | All damage together |
|---|---|---|---|---|
| 150 invoices | 96.6% → 96.6% | 23.4% → 93.3% | 46.1% → 94.3% | 15.2% → 85.4% |
| 121 receipts | 88.1% → 88.1% | 22.0% → 78.1% | 51.9% → 78.6% | 16.8% → 69.7% |
| 62 other tables | 92.9% → 94.1% | 48.1% → 92.3% | 28.5% → 87.6% | 14.0% → 82.9% |
| 71 CORD receipts | 45.3% → 45.3% | 4.7% → 18.8% | 44.1% → 44.1% | 5.8% → 9.4% |

## What this does not fix

- **Receipts from other shops.** CORD did not move: there the line detector finds 77% of the goods texts and the layout
  detector puts 70% of them in a table, so the table rules have little to work on. This needs training, not rules.
- **Tables with drawn lines.** Of the 31 changed readings of real pages that still differ in shape, 12 took the other path
  (drawn grid found or not found) and 11 found a drawn grid with one row or column more or less. `tables._drawn` and
  `_find_grid` were not touched.
- **The 19 damaged drawn tables** agree a little less with themselves (19 of 38 readings with the same shape, 20 before):
  rows that v1.0.0 chained in every reading are now divided in some readings and not in others.
- **Telling the user when a table is doubtful.** Two signals were tried and dropped. A count of cells that hold two texts
  side by side marked none of the 49 wrong drawn receipt tables. Reading the page a second time, 10% smaller, and asking
  whether both readings agree marked 20 of 45 wrong tables and 18 of 90 right ones, at twice the reading time.
- **The truth is drawn or foreign.** There is no real Khmer page with checked table cells. The 54 real pages only say
  whether two readings agree.
- One receipt photo is one receipt photo.

## What each older repair rule does

Each rule switched off alone, on the unchanged copy of 256 pages (140 drawn, 100 CORD, 16 real pages with a table; the
five rules for forms, lists and footers on all 54 real pages). "Rows right" is of 1,158 rows on drawn pages.

| Rule off | Pages that change | Rows right on drawn pages | Verdict |
|---|---|---|---|
| `tables.missed` | 29 | -154 | keep |
| `tables.gaps` | 29 | -114 (CORD: 17 to 8 of 221) | keep |
| `structure.grow_tables` | 52 | -113 (CORD: 17 to 8) | keep |
| `tables.snap` | 45 | -20 | keep |
| `tables.loose` | 38 | -17 | keep |
| `tables.short` | 22 | -10 | keep |
| `tables.cuts` | 18 | -1 | keep |
| `page.unstick` | 1 (the receipt photo: 4 goods rows right to 0) | 0 | keep until the detector is retrained |
| `page.undouble`, `page.whole_prices`, `page.drop_marks` | 14, 16, 4 | 0 | change text, not rows: this test cannot judge them |
| `page.merge_markers` | 32 | +8 (CORD: +1) | made for lists; it costs tables a little. Try it outside tables only |
| `structure.fit_tables` | 0 | 0 | no effect here; it was made for receipt photos this test lacks. Test on those before deleting |
| `structure.slip_cells` | 2 of 741 readings, both worse | | deleted |
| `forms.cuts`, `forms.fill`, `structure.mark_lists`, `page.silent`, `structure.part_footer` | 8, 2, 3, 2, 1 of 54 | | no truth for forms and lists here |

So the large repair rules earn their place on drawn pages, and the rule code did not shrink: 4,986 lines in v1.0.0,
5,156 now (structure, tables, forms, extract, page).

## The lasting answer

The rules repair what the detector gets wrong. `detect/augment.py` gives its training pages what real receipts have and
drawn pages lack (rows of dots under and between the texts of a row, curled paper). It is not used in a training yet.

## A rule for new rules

A change to `tables.py`, `structure.py`, `forms.py` or the repair steps in `page.py` is taken only when, on this test,
the total gets better and no group of pages gets worse. A rule made for one page is tried on all of them first.
