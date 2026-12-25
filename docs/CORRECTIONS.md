# Corrections from the Space

Visitors of the Space can fix the text of one line and send it. It is **off by default**: the panel
"Wrong text? Send the right one" shows only when the Space has both settings below.

## Switch it on

1. Create a **private** dataset, for example `Nary-ocr/nary-corrections`.
2. Create a fine-grained Hugging Face token that can write to **that dataset only**.
3. In the Space: Settings, Variables and secrets:
   - variable `CORRECTIONS_REPO` = `Nary-ocr/nary-corrections`
   - secret `CORRECTIONS_TOKEN` = the token
4. The Space restarts. Send one test correction and check that two files appear under `lines/`.

To switch it off, delete either setting.

## What is stored

Per correction, two files in `lines/<year-month>/`: `<id>.jpg` (the grey picture of that one line) and
`<id>.json` (what Nary read, the corrected text, confidence, kind of text, date, version, the consent
sentence). Not stored: the page, the file name, any account name or address. Nothing is stored
until the visitor ticks the consent box and presses Send. At most 60 corrections an hour for the whole Space.

Privacy note shown to visitors: *Only this line's picture, the two texts, the confidence, the kind of text
and the date are stored, in a private dataset: never your page, its file name or who you are. Do not send
names, ID numbers or anything private.*

A visitor gets the correction's id. When someone asks for a removal, delete the two files with that id
(and, if it was already used, drop it from the next training set).

## Before using them

- **Read every line yourself first.** Anyone can send anything: wrong text, private data, jokes.
- Delete lines with names, ID numbers, phone numbers or bank details.
- Never send or keep lines from KHOB or the KhmerEduDoc test pages: they are locked test sets.
- Keep part of the checked lines apart as a small dev set, by day, so a visitor's lines are never on both sides.
- Lines from the Space are the ones Nary found hard: good for training, but not a fair measure of accuracy.
