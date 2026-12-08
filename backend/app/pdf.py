import os

from fpdf import FPDF


def render(row, data):
    pdf = FPDF()
    pdf.add_page()
    pdf.add_font(
        "Report",
        fname=os.getenv(
            "REPORT_FONT",
            "C:/Windows/Fonts/arial.ttf"
            if os.name == "nt"
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ),
    )

    def line(s, size=11):
        pdf.set_font("Report", size=size)
        pdf.multi_cell(0, 8, str(s), new_x="LMARGIN", new_y="NEXT")

    pdf.set_text_color(22, 94, 97)
    line("AI Sentinel   /   Отчёт о проверке", 20)
    pdf.ln(5)
    pdf.set_text_color(28, 42, 60)
    line(row.name, 14)
    line(row.created + "   /   " + row.status)
    line("Время обработки, с   " + str(data.get("processing_s", "—")))
    for k, title in [("video", "Видео"), ("audio", "Аудио")]:
        c = data.get(k, {})
        r = c.get("report", {})
        pdf.ln(5)
        line(title + "   /   " + c.get("label", "UNKNOWN"), 15)
        line(c.get("status", "—"))
        if r:
            line(r["conclusion_ru"])
            line(f"Покрытие {r['coverage']:.1%}   /   {r['model']}")
            flags = [
                w
                for w in r.get("windows", r.get("intervals", []))
                if w.get("label", "TTS") == "TTS"
            ]
            if flags:
                line("Первые отмеченные интервалы, с")
                for w in flags[:10]:
                    line(f"{w['start_s']:.2f} – {w['end_s']:.2f}")
    for w in data["warnings"]:
        line(w)
    pdf.ln(6)
    line(
        "Оценки моделей не доказывают подделку или подлинность. "
        "Речь не связана с конкретным лицом. Полные наблюдения доступны в JSON.",
        10,
    )
    return bytes(pdf.output())
