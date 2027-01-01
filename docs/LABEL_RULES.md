# Layout label rules for doubtful cases (agreed 1 Jan 2027)

Used for the real dev and test pages and for new training pages. The labels themselves are in docs/layout_labels.txt.

1. **Slogans printed on photos** (brochures, posters): `paragraph`. Our own choice; no dataset guide we found covers it.
2. **Exam header:** the first line `title`, all centred lines under it one `header` box. The candidate strip at the top
   keeps its own `header` lines.
3. **A section line alone in heading style, numbered or not:** `heading`. `title` is only the name of the whole document.
4. **A line directly above a table:** `caption` when it introduces only that table, `heading` when it starts a section.
5. **Numbered exam questions** ("IV. (២០ពិន្ទុ) ..."): `list_item`. Section names in an exam ("២ សំនួរ", "៤ សំណេរ"): `heading`.
6. **"ចម្លើយ":** alone on its line with the solution under it: `heading`; on one line with the answer: `form_key`, and the
   answer `form_value`.

Open: ដំណោះស្រាយ, សម្រាយ, លំហាត់, lines that start with an arrow (⇨), a large "គំរូ" across a sample document.
