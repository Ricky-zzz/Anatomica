from pathlib import Path
import re
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn


THESIS_DIR = Path(__file__).resolve().parent
DRAFT_DIR = THESIS_DIR / "image" / "draft"
DEFAULT_OUTPUT = THESIS_DIR / "Thesis_Chapters_1_to_3.docx"


def set_cell_margins(cell, top=120, bottom=120, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_apa_table_borders(table):
    """
    Apply APA table format:
    Top line (single thin), bottom line of header (single thin), bottom line of table (single thin).
    No vertical borders, no interior horizontal borders.
    """
    tblPr = table._tbl.tblPr
    tblBorders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>\n'
        f'  <w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>\n'
        f'  <w:left w:val="none"/>\n'
        f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>\n'
        f'  <w:right w:val="none"/>\n'
        f'  <w:insideH w:val="none"/>\n'
        f'  <w:insideV w:val="none"/>\n'
        f"</w:tblBorders>"
    )
    tblPr.append(tblBorders)

    if len(table.rows) > 0:
        for cell in table.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            tcBorders = parse_xml(
                f'<w:tcBorders {nsdecls("w")}>\n'
                f'  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>\n'
                f"</w:tcBorders>"
            )
            tcPr.append(tcBorders)


def add_page_number_field(run):
    fldSimple = OxmlElement("w:fldSimple")
    fldSimple.set(qn("w:instr"), "PAGE")
    run._r.append(fldSimple)


def add_header_page_number(section):
    header = section.header
    header.is_linked_to_previous = False
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    run = p.add_run()
    run.font.name = "Arial"
    run.font.size = Pt(10)
    add_page_number_field(run)


def set_section_page_numbering(section, start_type="arabic", start_num=1):
    sectPr = section._sectPr
    pgNumType = sectPr.find(qn("w:pgNumType"))
    if pgNumType is None:
        pgNumType = OxmlElement("w:pgNumType")
        sectPr.append(pgNumType)
    pgNumType.set(qn("w:fmt"), "romanLower" if start_type == "roman" else "decimal")
    pgNumType.set(qn("w:start"), str(start_num))


def clean_latex_math(expr: str) -> str:
    """Convert inline/display LaTeX snippets into clean Unicode math text for Word."""
    s = expr.strip()
    replacements = [
        (r"\text{Accuracy}", "Accuracy"),
        (r"\text{Precision}", "Precision"),
        (r"\text{Recall}", "Recall"),
        (r"\text{F1 Score}", "F1 Score"),
        (r"\bar{T}", "T̄"),
        (r"\bar{x}", "x̄"),
        (r"\beta", "β"),
        (r"\theta", "θ"),
        (r"\psi", "ψ"),
        (r"\kappa", "κ"),
        (r"\alpha", "α"),
        (r"\sum", "Σ"),
        (r"\times", "×"),
        (r"\pm", "±"),
        (r"\ge", "≥"),
        (r"\le", "≤"),
        (r"B_s", "Bₛ"),
        (r"B_p", "Bₚ"),
        (r"B_e", "Bₑ"),
        (r"H_0", "H₀"),
        (r"H_1", "H₁"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    # Convert \frac{a}{b} -> (a) / (b)
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1) / (\2)", s)
    return s


def add_formatted_runs(p, text: str, font_name: str = "Arial", font_size: int = 12):
    """Render inline **bold**, *italic*, `code`, and $math$ spans cleanly into a Word paragraph."""
    # First normalize inline $...$ into plain Unicode math
    text = re.sub(r"\$([^$]+)\$", lambda m: clean_latex_math(m.group(1)), text)

    token_pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    for token in token_pattern.split(text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            run = p.add_run(token[2:-2])
            run.bold = True
            run.font.name = font_name
            run.font.size = Pt(font_size)
        elif token.startswith("*") and token.endswith("*"):
            run = p.add_run(token[1:-1])
            run.italic = True
            run.font.name = font_name
            run.font.size = Pt(font_size)
        elif token.startswith("`") and token.endswith("`"):
            run = p.add_run(token[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(max(font_size - 1, 9))
        else:
            run = p.add_run(token)
            run.font.name = font_name
            run.font.size = Pt(font_size)


class ThesisDocxBuilder:
    def __init__(self):
        self.doc = Document()
        self.table_counter = 0
        self.eq_counter = 0
        self.setup_page_properties()

    def setup_page_properties(self):
        section = self.doc.sections[0]
        section.page_width = Inches(8.5)
        section.page_height = Inches(11.0)
        # Margins: 1.5" Left (for binding), 1.0" Top, Right, Bottom
        section.left_margin = Inches(1.5)
        section.right_margin = Inches(1.0)
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.different_first_page_header_footer = True

        add_header_page_number(section)
        set_section_page_numbering(section, start_type="roman", start_num=1)

        style_normal = self.doc.styles["Normal"]
        font = style_normal.font
        font.name = "Arial"
        font.size = Pt(12)
        font.color.rgb = RGBColor(0, 0, 0)

    def add_chapter_title(self, chapter_num, title_text):
        p1 = self.doc.add_paragraph()
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p1.paragraph_format.line_spacing = 1.5
        p1.paragraph_format.space_before = Pt(24)
        p1.paragraph_format.space_after = Pt(12)
        run1 = p1.add_run(f"CHAPTER {chapter_num}\n\n{title_text.upper()}")
        run1.bold = True
        run1.font.name = "Arial"
        run1.font.size = Pt(12)

    def add_preliminary_title(self, title_text):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(24)
        p.paragraph_format.space_after = Pt(18)
        run = p.add_run(title_text.upper())
        run.bold = True
        run.font.name = "Arial"
        run.font.size = Pt(12)

    def add_major_heading(self, text):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 2.0
        p.paragraph_format.space_before = Pt(18)
        p.paragraph_format.space_after = Pt(6)
        run = p.add_run(text)
        run.bold = True
        run.font.name = "Arial"
        run.font.size = Pt(12)
        return p

    def add_subcomponent(self, text):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Inches(0.5)
        p.paragraph_format.line_spacing = 2.0
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(6)
        run = p.add_run(text)
        run.bold = True
        run.italic = True
        run.font.name = "Arial"
        run.font.size = Pt(12)
        return p

    def add_body_paragraph(self, text, indent=True):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 2.0
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        if indent:
            p.paragraph_format.first_line_indent = Inches(0.5)
        add_formatted_runs(p, text, font_name="Arial", font_size=12)
        return p

    def add_numbered_item(self, num_str, body_text):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 2.0
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.left_indent = Inches(0.5)
        p.paragraph_format.first_line_indent = Inches(-0.25)

        run_num = p.add_run(f"{num_str}. ")
        run_num.font.name = "Arial"
        run_num.font.size = Pt(12)
        add_formatted_runs(p, body_text, font_name="Arial", font_size=12)
        return p

    def add_bullet_item(self, body_text):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 2.0
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.left_indent = Inches(0.75)
        p.paragraph_format.first_line_indent = Inches(-0.25)

        run_bullet = p.add_run("•  ")
        run_bullet.font.name = "Arial"
        run_bullet.font.size = Pt(12)
        add_formatted_runs(p, body_text, font_name="Arial", font_size=12)
        return p

    def add_displayed_equation(self, eq_text, eq_num=None):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(8)

        run = p.add_run(clean_latex_math(eq_text))
        run.italic = True
        run.font.name = "Arial"
        run.font.size = Pt(12)

        if eq_num:
            run_num = p.add_run(f"    ({eq_num})")
            run_num.italic = False
            run_num.font.name = "Arial"
            run_num.font.size = Pt(12)
        return p

    def add_figure(self, fig_num_str, fig_title):
        p_box = self.doc.add_paragraph()
        p_box.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_box.paragraph_format.line_spacing = 1.0
        p_box.paragraph_format.space_before = Pt(14)
        p_box.paragraph_format.space_after = Pt(4)

        run_box = p_box.add_run(
            f"┌────────────────────────────────────────────────────────┐\n"
            f"│                 [ {fig_num_str}: {fig_title} ]                 │\n"
            f"│                                                        │\n"
            f"│       (Insert Architectural / Workflow Diagram Image)  │\n"
            f"└────────────────────────────────────────────────────────┘"
        )
        run_box.font.name = "Consolas"
        run_box.font.size = Pt(9.5)
        run_box.font.color.rgb = RGBColor(90, 90, 90)

        p_cap = self.doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.line_spacing = 1.0
        p_cap.paragraph_format.space_before = Pt(2)
        p_cap.paragraph_format.space_after = Pt(14)

        run_cap_lbl = p_cap.add_run(f"{fig_num_str}. ")
        run_cap_lbl.bold = True
        run_cap_lbl.font.name = "Arial"
        run_cap_lbl.font.size = Pt(11)

        run_cap_txt = p_cap.add_run(fig_title)
        run_cap_txt.italic = True
        run_cap_txt.font.name = "Arial"
        run_cap_txt.font.size = Pt(11)

    def add_table_title(self, table_num_str, table_title):
        p_num = self.doc.add_paragraph()
        p_num.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p_num.paragraph_format.line_spacing = 1.0
        p_num.paragraph_format.space_before = Pt(14)
        p_num.paragraph_format.space_after = Pt(2)
        run_num = p_num.add_run(table_num_str)
        run_num.bold = True
        run_num.font.name = "Arial"
        run_num.font.size = Pt(11)

        p_title = self.doc.add_paragraph()
        p_title.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p_title.paragraph_format.line_spacing = 1.0
        p_title.paragraph_format.space_before = Pt(0)
        p_title.paragraph_format.space_after = Pt(6)
        run_title = p_title.add_run(table_title)
        run_title.italic = True
        run_title.font.name = "Arial"
        run_title.font.size = Pt(11)

    def add_markdown_table(self, header_cells, data_rows, title=None):
        self.table_counter += 1
        table_num = f"Table 3.{self.table_counter}"
        if title:
            self.add_table_title(table_num, title)

        num_cols = len(header_cells)
        tbl = self.doc.add_table(rows=1 + len(data_rows), cols=num_cols)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False

        total_width = 6.0  # 8.5" - 1.5" left - 1.0" right
        col_width = Inches(total_width / num_cols)

        for j, text in enumerate(header_cells):
            cell = tbl.cell(0, j)
            cell.width = col_width
            p_c = cell.paragraphs[0]
            p_c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_c.paragraph_format.line_spacing = 1.0
            p_c.paragraph_format.space_before = Pt(2)
            p_c.paragraph_format.space_after = Pt(2)
            r = p_c.add_run(text.replace("**", "").strip())
            r.bold = True
            r.font.name = "Arial"
            r.font.size = Pt(10)
            set_cell_margins(cell, top=100, bottom=100, left=100, right=100)

        for i, row in enumerate(data_rows):
            for j, val in enumerate(row):
                if j >= num_cols:
                    continue
                cell = tbl.cell(i + 1, j)
                cell.width = col_width
                p_c = cell.paragraphs[0]
                p_c.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p_c.paragraph_format.line_spacing = 1.0
                p_c.paragraph_format.space_before = Pt(2)
                p_c.paragraph_format.space_after = Pt(2)
                add_formatted_runs(p_c, val.strip(), font_name="Arial", font_size=10)
                set_cell_margins(cell, top=80, bottom=80, left=100, right=100)

        set_apa_table_borders(tbl)

    def add_reference_entry(self, ref_text):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.5)
        p.paragraph_format.first_line_indent = Inches(-0.5)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.space_before = Pt(0)
        add_formatted_runs(p, ref_text, font_name="Arial", font_size=11)
        return p

    # ------------------------------------------------------------------
    # Preliminary Pages
    # ------------------------------------------------------------------
    def build_title_page(self):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(36)
        p.paragraph_format.space_after = Pt(12)

        run_inst = p.add_run("GOLDEN GATE COLLEGES\nCollege of Computer Studies\nBatangas City\n\n\n\n\n")
        run_inst.font.name = "Arial"
        run_inst.font.size = Pt(12)

        run_title = p.add_run(
            "COMPARATIVE EVALUATION OF DIFFUSION-BASED AND PARAMETRIC 3D RENDERING "
            "OF PATIENT FACIAL SIGNS FOR NURSING SIMULATION\n\n\n\n\n"
        )
        run_title.bold = True
        run_title.font.name = "Arial"
        run_title.font.size = Pt(14)

        run_sub = p.add_run(
            "A Capstone Project / Thesis Presented to\n"
            "The Faculty of the College of Computer Studies\n"
            "Golden Gate Colleges, Batangas City\n\n\n\n"
            "In Partial Fulfillment of the Requirements for the Degree\n"
            "Bachelor of Science in Computer Science\n\n\n\n\n"
        )
        run_sub.font.name = "Arial"
        run_sub.font.size = Pt(12)

        run_author = p.add_run(
            "NATHANIEL PATRICK L. RAMOS\n"
            "Researcher\n\n\n"
            "December 2026\n"
        )
        run_author.bold = True
        run_author.font.name = "Arial"
        run_author.font.size = Pt(12)

    def build_approval_sheet(self):
        self.doc.add_page_break()
        self.add_preliminary_title("Approval Sheet")
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 2.0
        p.paragraph_format.first_line_indent = Inches(0.5)
        p.add_run(
            'This capstone project titled "COMPARATIVE EVALUATION OF DIFFUSION-BASED AND PARAMETRIC 3D '
            'RENDERING OF PATIENT FACIAL SIGNS FOR NURSING SIMULATION", prepared and submitted by '
            "NATHANIEL PATRICK L. RAMOS in partial fulfillment of the requirements for the degree "
            "Bachelor of Science in Computer Science, has been examined and recommended for oral "
            "examination and acceptance."
        )

        p_sig = self.doc.add_paragraph()
        p_sig.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_sig.paragraph_format.line_spacing = 1.15
        p_sig.paragraph_format.space_before = Pt(36)
        p_sig.add_run("______________________________\nAdviser\n\n\n")

        p_panel = self.doc.add_paragraph()
        p_panel.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_panel.paragraph_format.line_spacing = 2.0
        p_panel.paragraph_format.first_line_indent = Inches(0.5)
        p_panel.add_run(
            "Approved by the Committee on Oral Examination with a grade of ________ on December 12, 2026."
        )

        p_sigs = self.doc.add_paragraph()
        p_sigs.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_sigs.paragraph_format.line_spacing = 1.15
        p_sigs.paragraph_format.space_before = Pt(36)
        p_sigs.add_run(
            "______________________________             ______________________________\n"
            "Panel Member                                Panel Member\n\n\n\n"
            "______________________________\n"
            "Dean, College of Computer Studies\n"
        )

    def build_acknowledgements(self):
        self.doc.add_page_break()
        self.add_preliminary_title("Acknowledgements")
        self.add_body_paragraph(
            "The researcher wishes to express his sincere gratitude to the individuals whose guidance, clinical "
            "expertise, and encouragement made this capstone research possible."
        )
        self.add_body_paragraph(
            "First, to the clinical lead and faculty members of the College of Nursing at Golden Gate Colleges, "
            "for their collaboration, clinical insight, and evaluation sessions that shaped the pedagogical "
            "requirements and clinical sign catalog of this study."
        )
        self.add_body_paragraph(
            "To the thesis adviser and panel of examiners, for their critical review and constructive feedback "
            "that sharpened the methodological design and experimental boundaries of this research."
        )
        self.add_body_paragraph(
            "To the researcher's family and colleagues, whose steady moral, financial, and emotional support "
            "carried this work forward."
        )
        self.add_body_paragraph(
            "Above all, to Almighty God, the source of wisdom, strength, and perseverance throughout this journey."
        )

    def build_abstract(self):
        self.doc.add_page_break()
        self.add_preliminary_title("Abstract")
        self.add_body_paragraph(
            "Written nursing simulation scenarios describe physical assessment findings in prose, yet students "
            "cannot actually see the patient's face. Signs such as scleral jaundice, lip pallor, perioral cyanosis, "
            "unilateral ptosis, and facial droop must be imagined from text alone, adding extraneous cognitive load. "
            "While generative diffusion models can synthesize realistic portraits, published evaluations show that "
            "they struggle with asymmetric clinical signs, hallucinate artifacts, and skew heavily toward lighter "
            "skin tones. Parametric three-dimensional head models trade photorealism for deterministic control over "
            "albedo, regional tints, and localized facial deformation."
        )
        self.add_body_paragraph(
            "This study develops **Anatomica**, a comparative scenario-to-face rendering engine and Web Studio "
            "designed for integration into Chansey, an educational Hospital Information System (HIS), and evaluates "
            "diffusion-based image generation (Arm 1, via cloud diffusion and multimodal editing APIs) against "
            "parametric 3D head rendering (Arm 2, via FLAME 2023 Open on CPU, exporting both frontal PNG and "
            "interactive `.glb` meshes) under one constant agentic pipeline. Holding LLM clinical parsing and "
            "refinement (OpenCode Inference), disease-to-sign expansion, standardized `TraitSchema` normalization, "
            "and VLM checklist verification constant, both modalities are evaluated across 24 to 30 pre-registered "
            "nursing scenarios spanning 11 cataloged facial signs and the 10-point Monk Skin Tone Scale on per-trait "
            "fidelity, edit/retry count, hallucinated extra signs, faculty-rated plausibility and teaching usefulness, "
            "skin-tone concordance, latency, token consumption, and hardware footprint."
        )

        p_kw = self.doc.add_paragraph()
        p_kw.paragraph_format.line_spacing = 2.0
        p_kw.paragraph_format.first_line_indent = Inches(0.5)
        p_kw.paragraph_format.space_before = Pt(12)
        r_kw_lbl = p_kw.add_run("Keywords: ")
        r_kw_lbl.bold = True
        r_kw_lbl.font.name = "Arial"
        r_kw_lbl.font.size = Pt(12)
        r_kw_txt = p_kw.add_run(
            "Nursing Informatics, Nursing Education, Diffusion Models, Parametric 3D Head, FLAME, "
            "Clinical Facial Signs, Monk Skin Tone Scale, Educational Hospital Information System"
        )
        r_kw_txt.italic = True
        r_kw_txt.font.name = "Arial"
        r_kw_txt.font.size = Pt(12)

    def build_toc(self):
        self.doc.add_page_break()
        self.add_preliminary_title("Table of Contents")

        toc_items = [
            ("TITLE PAGE", "i"),
            ("APPROVAL SHEET", "ii"),
            ("ACKNOWLEDGEMENTS", "iii"),
            ("ABSTRACT", "iv"),
            ("TABLE OF CONTENTS", "v"),
            ("LIST OF TABLES", "vi"),
            ("LIST OF FIGURES", "vii"),
            ("CHAPTER 1: THE PROBLEM AND ITS BACKGROUND", "1"),
            ("    Introduction", "1"),
            ("    Background of the Study", "1"),
            ("    Statement of the Problem", "3"),
            ("    Objectives of the Study", "4"),
            ("    Significance of the Study", "5"),
            ("    Scope and Limitations", "6"),
            ("    References", "8"),
            ("CHAPTER 2: REVIEW OF RELATED LITERATURE AND STUDIES", "10"),
            ("    Related Literature", "10"),
            ("        Latent Diffusion, Prompt Grounding, and Instruction-Based Editing", "10"),
            ("        Visual Failure in AI-Generated Clinical Images", "11"),
            ("        Skin-Tone Bias in AI-Generated Medical Imagery", "12"),
            ("        Parametric 3D Face Modeling", "13"),
            ("        VLM-Based Verification of Generated Images", "14"),
            ("        Privacy, Identity Leakage, and Synthetic Patient Ethics", "14"),
            ("    Related Studies", "15"),
            ("    Gaps in the Literature", "16"),
            ("    Synthesis of the Reviewed Literature and Studies", "17"),
            ("    Theoretical Framework", "18"),
            ("    References", "20"),
            ("CHAPTER 3: METHODOLOGY", "23"),
            ("    Software Development Life Cycle (SDLC) Model", "23"),
            ("    System Development Tools", "25"),
            ("    Experimental Stimuli and Evaluation Dataset", "26"),
            ("    Algorithms and Modalities Applied", "27"),
            ("        Arm 1: Diffusion-Based Image Generation (Cloud APIs & VLM Edit Loop)", "28"),
            ("        Arm 2: Parametric 3D Head Generation (FLAME 2023 Open)", "29"),
            ("    Methods of Evaluation", "30"),
            ("    System Architecture", "33"),
            ("    Data Flow Diagram (DFD)", "34"),
            ("    Entity-Relationship Diagram (ERD)", "35"),
            ("    Use Case Diagrams", "36"),
            ("    Sequence Diagram", "37"),
            ("    Constant Agentic Pipeline Diagram", "38"),
            ("    Software Requirements Specification (SRS)", "39"),
            ("    References", "41"),
        ]

        for item, page in toc_items:
            p = self.doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.space_before = Pt(0)

            run_item = p.add_run(item)
            run_item.font.name = "Arial"
            run_item.font.size = Pt(11)
            if item.startswith("CHAPTER") or item.isupper():
                run_item.bold = True

            run_dots = p.add_run(f" {'.' * max(2, (68 - len(item)))} ")
            run_dots.font.name = "Arial"
            run_dots.font.size = Pt(11)
            run_dots.font.color.rgb = RGBColor(140, 140, 140)

            run_pg = p.add_run(page)
            run_pg.font.name = "Arial"
            run_pg.font.size = Pt(11)
            if item.startswith("CHAPTER"):
                run_pg.bold = True

    def build_list_of_tables(self):
        self.doc.add_page_break()
        self.add_preliminary_title("List of Tables")

        tables = [
            ("Table 3.1", "Five-Point Likert Scale Interpretation for Clinical Plausibility and Teaching Usefulness", "31"),
            ("Table 3.2", "System Requirements Specification (Hardware, Software, Network, and Environment)", "39"),
        ]

        for num, title, page in tables:
            p = self.doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.space_before = Pt(0)

            run_num = p.add_run(f"{num}. ")
            run_num.bold = True
            run_num.font.name = "Arial"
            run_num.font.size = Pt(11)

            run_title = p.add_run(title)
            run_title.font.name = "Arial"
            run_title.font.size = Pt(11)

            run_dots = p.add_run(f" {'.' * max(2, (60 - len(title)))} ")
            run_dots.font.name = "Arial"
            run_dots.font.size = Pt(11)
            run_dots.font.color.rgb = RGBColor(140, 140, 140)

            run_pg = p.add_run(page)
            run_pg.bold = True
            run_pg.font.name = "Arial"
            run_pg.font.size = Pt(11)

    def build_list_of_figures(self):
        self.doc.add_page_break()
        self.add_preliminary_title("List of Figures")

        figures = [
            ("Figure 3.1", "Rapid Application Development (RAD) Model", "23"),
            ("Figure 3.2", "Experimental Stimulus Comparison Across Rendering Modalities", "27"),
            ("Figure 3.3", "Comparison of Arm 1 and Arm 2 Rendering Pipelines", "28"),
            ("Figure 3.4", "Three-Tier System Architecture of Anatomica and Chansey HIS", "33"),
            ("Figure 3.5", "Level 0 Context Data Flow Diagram", "34"),
            ("Figure 3.6", "Level 1 Data Flow Diagram of the Fixed Comparative Pipeline", "35"),
            ("Figure 3.7", "Entity-Relationship Diagram (ERD)", "35"),
            ("Figure 3.8", "Faculty Use Case Diagram", "36"),
            ("Figure 3.9", "Student Use Case Diagram", "37"),
            ("Figure 3.10", "Sequence Diagram for Patient Face Generation and Verification", "37"),
            ("Figure 3.11", "Constant Agentic Generation and Verification Pipeline", "38"),
        ]

        for num, title, page in figures:
            p = self.doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.space_before = Pt(0)

            run_num = p.add_run(f"{num}. ")
            run_num.bold = True
            run_num.font.name = "Arial"
            run_num.font.size = Pt(11)

            run_title = p.add_run(title)
            run_title.font.name = "Arial"
            run_title.font.size = Pt(11)

            run_dots = p.add_run(f" {'.' * max(2, (62 - len(title)))} ")
            run_dots.font.name = "Arial"
            run_dots.font.size = Pt(11)
            run_dots.font.color.rgb = RGBColor(140, 140, 140)

            run_pg = p.add_run(page)
            run_pg.bold = True
            run_pg.font.name = "Arial"
            run_pg.font.size = Pt(11)

    def start_main_section(self):
        section = self.doc.add_section()
        section.page_width = Inches(8.5)
        section.page_height = Inches(11.0)
        section.left_margin = Inches(1.5)
        section.right_margin = Inches(1.0)
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.different_first_page_header_footer = False

        add_header_page_number(section)
        set_section_page_numbering(section, start_type="arabic", start_num=1)

    # ------------------------------------------------------------------
    # Markdown-Driven Chapter Renderer
    # ------------------------------------------------------------------
    def render_chapter_from_markdown(self, md_path: Path, chapter_num: int, add_break: bool = False):
        if add_break:
            self.doc.add_page_break()

        lines = md_path.read_text(encoding="utf-8").splitlines()
        in_code_block = False
        in_references = False
        pending_table_title = None
        i = 0

        while i < len(lines):
            raw = lines[i]
            stripped = raw.strip()

            # Skip horizontal rules and blank lines
            if not stripped or stripped == "---":
                i += 1
                continue

            # Code fences (mermaid / ASCII figure blocks) — skipped; caption below renders add_figure()
            if stripped.startswith("```"):
                in_code_block = not in_code_block
                i += 1
                continue
            if in_code_block:
                i += 1
                continue

            # Chapter title (# Chapter X followed by ## Subtitle)
            if stripped.startswith("# "):
                i += 1
                subtitle = ""
                while i < len(lines):
                    nxt = lines[i].strip()
                    if not nxt:
                        i += 1
                        continue
                    if nxt.startswith("## "):
                        subtitle = nxt[3:].strip()
                        i += 1
                    break
                self.add_chapter_title(chapter_num, subtitle)
                continue

            if stripped.startswith("## "):
                self.add_chapter_title(chapter_num, stripped[3:].strip())
                i += 1
                continue

            # Major heading (### ...)
            if stripped.startswith("### "):
                heading = stripped[4:].strip()
                in_references = heading.lower() == "references"
                self.add_major_heading(heading)
                i += 1
                continue

            # Sub-heading (#### ...)
            if stripped.startswith("#### "):
                sub = stripped[5:].strip()
                # Detect table title headers like "#### Table 3.1: System Requirements"
                m_tbl = re.match(r"^Table\s+[\d.]+:\s*(.+)$", sub)
                if m_tbl:
                    pending_table_title = m_tbl.group(1).strip()
                else:
                    self.add_subcomponent(sub)
                i += 1
                continue

            # Figure caption (**[Figure 3.X: Title]**)
            m_fig = re.match(r"^\*\*\[(Figure\s+[\d.]+):\s*(.+?)\]\*\*$", stripped)
            if m_fig:
                self.add_figure(m_fig.group(1).strip(), m_fig.group(2).strip())
                i += 1
                continue

            # Display equation ($$...$$)
            if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
                self.eq_counter += 1
                self.add_displayed_equation(stripped[2:-2].strip(), eq_num=f"3.{self.eq_counter}")
                i += 1
                continue

            # Markdown table
            if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s\-:|]+\|$", lines[i + 1].strip()):
                header_cells = [c.strip() for c in stripped.strip("|").split("|")]
                i += 2  # skip header and separator
                data_rows = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    row_cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                    data_rows.append(row_cells)
                    i += 1
                default_title = (
                    "Five-Point Likert Scale Interpretation for Clinical Plausibility and Teaching Usefulness"
                    if "Scale Value" in header_cells[0]
                    else (pending_table_title or "System Requirements Specification")
                )
                self.add_markdown_table(header_cells, data_rows, title=pending_table_title or default_title)
                pending_table_title = None
                continue

            # References section entries
            if in_references:
                self.add_reference_entry(stripped)
                i += 1
                continue

            # Numbered list item
            m_num = re.match(r"^(\d+)\.\s+(.+)$", stripped)
            if m_num:
                self.add_numbered_item(m_num.group(1), m_num.group(2))
                i += 1
                continue

            # Bullet list item
            m_bul = re.match(r"^[-*]\s+(.+)$", stripped)
            if m_bul:
                self.add_bullet_item(m_bul.group(1))
                i += 1
                continue

            # Standard body paragraph
            self.add_body_paragraph(stripped)
            i += 1

    def save(self, filepath: Path):
        filepath.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(filepath))
        print(f"Document successfully created and saved to: {filepath}")


def main():
    builder = ThesisDocxBuilder()

    print("Building Preliminary Pages (Roman Numerals)...")
    builder.build_title_page()
    builder.build_approval_sheet()
    builder.build_acknowledgements()
    builder.build_abstract()
    builder.build_toc()
    builder.build_list_of_tables()
    builder.build_list_of_figures()

    print("Transitioning to Main Body (Arabic Numerals)...")
    builder.start_main_section()

    print("Building Chapter 1 from chapter1_draft.md...")
    builder.render_chapter_from_markdown(DRAFT_DIR / "chapter1_draft.md", chapter_num=1, add_break=False)

    print("Building Chapter 2 from chapter2_draft.md...")
    builder.render_chapter_from_markdown(DRAFT_DIR / "chapter2_draft.md", chapter_num=2, add_break=True)

    print("Building Chapter 3 from chapter3_draft.md...")
    builder.render_chapter_from_markdown(DRAFT_DIR / "chapter3_draft.md", chapter_num=3, add_break=True)

    builder.save(DEFAULT_OUTPUT)


if __name__ == "__main__":
    main()
