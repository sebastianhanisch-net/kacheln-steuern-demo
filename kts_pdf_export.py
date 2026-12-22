"""PDF-Bericht (fpdf2, Kernschrift Helvetica; nur Zeichen aus Latin-1). fpdf wird erst beim Erzeugen geladen."""


def latin(text: str) -> str:
    for alt, neu in (("–", "-"), ("—", "-"), ("„", '"'), ("“", '"'), ("→", "->"), ("…", "..."), ("**", ""), ("ε", "eps"), ("α", "alpha"), ("γ", "gamma"),
                     ("×", "x"), ("≤", "<="), ("≥", ">="), (" ", " "), ("−", "-"), ("·", "*")):
        text = text.replace(alt, neu)
    return text.encode("latin-1", "replace").decode("latin-1")


def bericht(einstellungen: list, zeilen: list, verdikte: list) -> bytes:
    """einstellungen: Zeilen Text; zeilen: [(Name, Wert)]; verdikte: Zeilen Text."""
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 9, latin("Steuern mit Näherung"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for z in einstellungen:
        pdf.multi_cell(0, 5.5, latin(z), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    for name, wert in zeilen:
        pdf.cell(110, 6.5, latin(name), border=1)
        pdf.cell(60, 6.5, latin(wert), border=1, align="R", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    for v in verdikte:
        pdf.multi_cell(0, 5.5, latin(v), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)
    pdf.multi_cell(0, 5.5, latin("Alle Werte stammen aus einem Modell (Lagerfläche mit gewählten Maßen), nicht aus Betriebsdaten."), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
