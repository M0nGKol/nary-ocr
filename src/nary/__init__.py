"""Nary: a small, CPU-first Khmer OCR model trained from scratch.

    import nary
    page = nary.read_page("letter.jpg")        # every line: box, text, confidence, reading order
    print(page.to_text())
    pages = nary.read_pdf("report.pdf")
"""
__version__ = "0.3.0b3"

_PAGE = ("read_page", "read_pdf", "PageReader", "Page")


def __getattr__(name):   # load the page reader only when it is used (training code never needs it)
    if name in _PAGE:
        from . import page
        return getattr(page, name)
    raise AttributeError(f"module 'nary' has no attribute {name!r}")
