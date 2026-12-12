from pathlib import Path

from fpdf import FPDF


MAX_BRANCHES = 6
MAX_POINTS_PER_BRANCH = 4
MAX_POINT_LENGTH = 140

def build_topic_mind_map(topic: str) -> dict[str, object]:
    topic = topic.strip()
    if not topic:
        raise ValueError("اكتب اسم الموضوع لإنشاء المخطط الذهني.")
    if len(topic) > 120:
        topic = topic[:120]

    branch_titles = [
        "التعريف",
        "العناصر",
        "الخصائص",
        "الخطوات",
        "الأمثلة",
        "الخلاصة",
    ]
    return {
        "title": topic,
        "branches": [
            {"title": branch_title, "points": []}
            for branch_title in branch_titles
        ],
        "takeaways": [],
    }


def render_mind_map_pdf(
    title: str,
    branches: list[dict[str, object]],
    takeaways: list[str],
    font_path: Path,
) -> bytes:
    if not branches:
        raise ValueError("أضف فرعاً واحداً على الأقل قبل تنزيل المخطط.")

    pdf = FPDF(orientation="L", unit="mm", format="A3")
    pdf.set_margins(12, 10, 12)
    pdf.add_page()
    pdf.add_font("Amiri", fname=str(font_path))
    pdf.set_text_shaping(
        use_shaping_engine=True,
        direction="rtl",
        script="arab",
        language="ara",
    )
    page_width = pdf.w
    page_height = pdf.h
    margin = 12

    pdf.set_fill_color(247, 249, 253)
    pdf.rect(0, 0, page_width, page_height, style="F")

    root_width = 170
    root_x = (page_width - root_width) / 2
    root_y = 12
    root_height = 22
    pdf.set_fill_color(35, 54, 91)
    pdf.set_draw_color(35, 54, 91)
    pdf.rect(root_x, root_y, root_width, root_height, style="DF")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Amiri", size=18)
    pdf.set_xy(root_x + 5, root_y + 5)
    pdf.multi_cell(
        root_width - 10,
        8,
        text=title[:120],
        align="C",
    )

    branch_top = 65
    card_height = 164
    gap = 5
    branch_count = len(branches)
    card_width = (page_width - 2 * margin - gap * (branch_count - 1)) / branch_count
    centers = [
        margin + index * (card_width + gap) + card_width / 2
        for index in range(branch_count)
    ]
    connector_y = 49
    root_center = page_width / 2
    pdf.set_draw_color(155, 169, 193)
    pdf.set_line_width(0.7)
    pdf.line(root_center, root_y + root_height, root_center, connector_y)
    pdf.line(min(centers), connector_y, max(centers), connector_y)
    for center in centers:
        pdf.line(center, connector_y, center, branch_top)

    palettes = [
        ((87, 105, 220), (239, 241, 255)),
        ((18, 147, 139), (231, 248, 245)),
        ((216, 145, 44), (255, 247, 231)),
        ((55, 125, 190), (232, 244, 253)),
        ((190, 84, 119), (255, 238, 244)),
        ((106, 137, 79), (241, 247, 232)),
    ]
    for index, branch in enumerate(branches):
        x = margin + index * (card_width + gap)
        accent, background = palettes[index % len(palettes)]
        pdf.set_fill_color(*background)
        pdf.set_draw_color(*accent)
        pdf.rect(x, branch_top, card_width, card_height, style="DF")
        pdf.set_fill_color(*accent)
        pdf.rect(x, branch_top, card_width, 21, style="F")

        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Amiri", size=12)
        pdf.set_xy(x + 4, branch_top + 3)
        pdf.multi_cell(
            card_width - 8,
            6,
            text=str(branch["title"])[:80],
            align="R",
        )

        pdf.set_text_color(42, 48, 62)
        pdf.set_font("Amiri", size=10)
        y = branch_top + 27
        for point in branch["points"][:MAX_POINTS_PER_BRANCH]:
            if y >= branch_top + card_height - 8:
                break
            pdf.set_xy(x + 4, y)
            pdf.multi_cell(
                card_width - 8,
                6,
                text=f"• {str(point)[:MAX_POINT_LENGTH]}",
                align="R",
            )
            y = pdf.get_y() + 2

    takeaway_y = branch_top + card_height + 8
    if takeaways:
        pdf.set_fill_color(255, 255, 255)
        pdf.set_draw_color(218, 224, 234)
        pdf.rect(margin, takeaway_y, page_width - 2 * margin, 38, style="DF")
        pdf.set_text_color(35, 54, 91)
        pdf.set_font("Amiri", size=12)
        pdf.set_xy(margin + 6, takeaway_y + 2)
        pdf.cell(0, 7, text="خلاصة سريعة", align="R")
        pdf.set_text_color(70, 77, 91)
        pdf.set_font("Amiri", size=9)
        pdf.set_xy(margin + 6, takeaway_y + 11)
        pdf.multi_cell(
            page_width - 2 * margin - 12,
            6,
            text="   •   ".join(takeaways[:3]),
            align="R",
        )

    pdf.set_text_color(125, 132, 145)
    pdf.set_font("Amiri", size=8)
    pdf.set_xy(margin, page_height - 12)
    pdf.cell(
        page_width - 2 * margin,
        5,
        text="Digital | خريطة ذهنية محلية",
        align="L",
    )
    return bytes(pdf.output())
